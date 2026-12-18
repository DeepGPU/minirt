#include "src/cubin_loader.h"

#include <elf.h>

#include <cstring>

namespace mini_runtime {
namespace {

constexpr uint8_t kFmtNval = 0x01;
constexpr uint8_t kFmtBval = 0x02;
constexpr uint8_t kFmtHval = 0x03;
constexpr uint8_t kFmtSval = 0x04;

constexpr uint8_t kAttrParamCbank = 0x0a;
constexpr uint8_t kAttrKparamInfo = 0x17;
constexpr uint8_t kAttrCbankParamSize = 0x19;
constexpr uint8_t kAttrMaxStackSize = 0x23;
constexpr uint8_t kAttrRegCount = 0x2f;

constexpr uint32_t kRelocCuda64 = 0x02;

constexpr const char* kMercuryPrefix = ".nv.merc.";
constexpr const char* kGlobalInitSection = ".nv.global.init";
constexpr const char* kConstantPrefix = ".nv.constant";

bool fail(std::string* error, const char* message) {
    if (error != nullptr) {
        *error = message;
    }
    return false;
}

bool is_mercury(const std::string& name) {
    return name.rfind(kMercuryPrefix, 0) == 0;
}

class Reader {
public:
    Reader(const uint8_t* base, size_t size) : base_(base), size_(size) {}

    bool in_range(size_t offset, size_t length) const {
        return offset <= size_ && length <= size_ - offset;
    }

    template <typename T>
    bool read(size_t offset, T* value) const {
        if (!in_range(offset, sizeof(T))) {
            return false;
        }
        std::memcpy(value, base_ + offset, sizeof(T));
        return true;
    }

    const uint8_t* at(size_t offset) const { return base_ + offset; }

private:
    const uint8_t* base_;
    size_t size_;
};

struct NvInfoEntry {
    uint8_t attribute = 0;
    const uint8_t* data = nullptr;
    size_t size = 0;
    uint16_t immediate = 0;
};

bool parse_nv_info(const uint8_t* data,
                   size_t size,
                   std::vector<NvInfoEntry>* entries,
                   std::string* error) {
    size_t cursor = 0;
    while (cursor + 2 <= size) {
        const uint8_t format = data[cursor];
        const uint8_t attribute = data[cursor + 1];
        cursor += 2;

        NvInfoEntry entry;
        entry.attribute = attribute;
        switch (format) {
            case kFmtNval:
                break;
            case kFmtBval:
            case kFmtHval: {
                if (cursor + 2 > size) {
                    return fail(error, "truncated .nv.info immediate value");
                }
                uint16_t immediate = 0;
                std::memcpy(&immediate, data + cursor, sizeof(immediate));
                entry.immediate = immediate;
                cursor += 2;
                break;
            }
            case kFmtSval: {
                if (cursor + 2 > size) {
                    return fail(error, "truncated .nv.info value length");
                }
                uint16_t length = 0;
                std::memcpy(&length, data + cursor, sizeof(length));
                cursor += 2;
                if (length > size - cursor) {
                    return fail(error, "truncated .nv.info value");
                }
                entry.data = data + cursor;
                entry.size = length;
                cursor += length;
                break;
            }
            default:
                return fail(error, "unknown .nv.info entry format");
        }
        entries->push_back(entry);
    }
    if (cursor != size) {
        return fail(error, "trailing bytes in .nv.info section");
    }
    return true;
}

}

bool load_cubin(const void* image,
                size_t size,
                const char* kernel_name,
                CubinKernel* out,
                std::string* error) {
    if (image == nullptr || out == nullptr) {
        return fail(error, "null argument");
    }
    const Reader reader(static_cast<const uint8_t*>(image), size);

    Elf64_Ehdr header = {};
    if (!reader.read(0, &header)) {
        return fail(error, "image smaller than an ELF header");
    }
    if (std::memcmp(header.e_ident, ELFMAG, SELFMAG) != 0 ||
        header.e_ident[EI_CLASS] != ELFCLASS64 ||
        header.e_ident[EI_DATA] != ELFDATA2LSB) {
        return fail(error, "not a little-endian 64-bit ELF image");
    }
    if (header.e_shentsize != sizeof(Elf64_Shdr) || header.e_shnum == 0) {
        return fail(error, "unexpected section header table");
    }
    if (!reader.in_range(header.e_shoff,
                         static_cast<size_t>(header.e_shnum) * sizeof(Elf64_Shdr))) {
        return fail(error, "section header table out of range");
    }
    if (header.e_shstrndx >= header.e_shnum) {
        return fail(error, "invalid section name table index");
    }

    std::vector<Elf64_Shdr> sections(header.e_shnum);
    for (uint16_t index = 0; index < header.e_shnum; ++index) {
        reader.read(header.e_shoff + index * sizeof(Elf64_Shdr), &sections[index]);
        const Elf64_Shdr& section = sections[index];
        if (section.sh_type != SHT_NOBITS &&
            !reader.in_range(section.sh_offset, section.sh_size)) {
            return fail(error, "section contents out of range");
        }
    }

    const Elf64_Shdr& shstr = sections[header.e_shstrndx];
    auto section_name = [&](const Elf64_Shdr& section) -> std::string {
        if (section.sh_name >= shstr.sh_size) {
            return std::string();
        }
        const char* base = reinterpret_cast<const char*>(reader.at(shstr.sh_offset));
        const size_t available = shstr.sh_size - section.sh_name;
        return std::string(base + section.sh_name,
                           ::strnlen(base + section.sh_name, available));
    };

    std::vector<std::string> names(sections.size());
    for (size_t index = 0; index < sections.size(); ++index) {
        names[index] = section_name(sections[index]);
    }

    size_t symtab_index = 0;
    for (size_t index = 0; index < sections.size(); ++index) {
        if (sections[index].sh_type == SHT_SYMTAB && !is_mercury(names[index])) {
            symtab_index = index;
            break;
        }
    }
    if (symtab_index == 0) {
        return fail(error, "no symbol table");
    }
    const Elf64_Shdr& symtab = sections[symtab_index];
    if (symtab.sh_entsize != sizeof(Elf64_Sym) || symtab.sh_link >= sections.size()) {
        return fail(error, "unexpected symbol table layout");
    }
    const Elf64_Shdr& strtab = sections[symtab.sh_link];
    const size_t symbol_count = symtab.sh_size / sizeof(Elf64_Sym);

    std::vector<Elf64_Sym> symbols(symbol_count);
    for (size_t index = 0; index < symbol_count; ++index) {
        reader.read(symtab.sh_offset + index * sizeof(Elf64_Sym), &symbols[index]);
    }
    auto symbol_name = [&](const Elf64_Sym& symbol) -> std::string {
        if (symbol.st_name >= strtab.sh_size) {
            return std::string();
        }
        const char* base = reinterpret_cast<const char*>(reader.at(strtab.sh_offset));
        const size_t available = strtab.sh_size - symbol.st_name;
        return std::string(base + symbol.st_name,
                           ::strnlen(base + symbol.st_name, available));
    };

    CubinKernel result;
    result.sm_arch = header.e_ident[EI_ABIVERSION] >= 8 ? (header.e_flags >> 8) & 0xff
                                                        : header.e_flags & 0xff;
    if (kernel_name != nullptr) {
        result.name = kernel_name;
    } else {
        for (const std::string& name : names) {
            if (name.rfind(".text.", 0) == 0) {
                result.name = name.substr(std::strlen(".text."));
                break;
            }
        }
    }

    const std::string text_name = ".text." + result.name;
    size_t text_index = 0;
    for (size_t index = 0; index < sections.size(); ++index) {
        if (names[index] == text_name && !is_mercury(names[index])) {
            text_index = index;
            break;
        }
    }
    if (text_index == 0) {
        return fail(error, "kernel .text section not found");
    }
    const Elf64_Shdr& text = sections[text_index];
    if (text.sh_size == 0 || (text.sh_size & 3) != 0) {
        return fail(error, "kernel .text section has an unusable size");
    }
    result.code.resize(text.sh_size / sizeof(uint32_t));
    std::memcpy(result.code.data(), reader.at(text.sh_offset), text.sh_size);
    result.barrier_count = (text.sh_flags >> 20) & 0x1f;

    size_t global_init_index = 0;
    for (size_t index = 0; index < sections.size(); ++index) {
        if (names[index] == kGlobalInitSection) {
            global_init_index = index;
            break;
        }
    }
    if (global_init_index != 0) {
        const Elf64_Shdr& global_init = sections[global_init_index];
        if ((global_init.sh_size & 3) != 0) {
            return fail(error, ".nv.global.init size is not a multiple of 4");
        }
        result.global_init.resize(global_init.sh_size / sizeof(uint32_t));
        std::memcpy(result.global_init.data(),
                    reader.at(global_init.sh_offset),
                    global_init.sh_size);

        for (const Elf64_Sym& symbol : symbols) {
            if (symbol.st_shndx != global_init_index ||
                ELF64_ST_TYPE(symbol.st_info) != STT_OBJECT) {
                continue;
            }
            std::string name = symbol_name(symbol);
            if (name.empty() || symbol.st_value + symbol.st_size > global_init.sh_size) {
                continue;
            }
            CubinGlobal global;
            global.name = std::move(name);
            global.offset = static_cast<uint32_t>(symbol.st_value);
            global.size = static_cast<uint32_t>(symbol.st_size);
            result.globals.push_back(std::move(global));
        }
    }

    for (size_t index = 0; index < sections.size(); ++index) {
        const std::string& name = names[index];
        if (is_mercury(name) || name.rfind(kConstantPrefix, 0) != 0) {
            continue;
        }
        const std::string suffix = name.substr(std::strlen(kConstantPrefix));
        if (suffix.empty() || suffix.find('.') != std::string::npos) {
            continue;
        }
        uint32_t bank = 0;
        for (char digit : suffix) {
            if (digit < '0' || digit > '9') {
                return fail(error, "unparsable constant bank number");
            }
            bank = bank * 10 + static_cast<uint32_t>(digit - '0');
        }
        const Elf64_Shdr& section = sections[index];
        ConstantBankImage bank_image;
        bank_image.bank = bank;
        bank_image.data.resize(section.sh_size);
        if (section.sh_size != 0) {
            std::memcpy(bank_image.data.data(),
                        reader.at(section.sh_offset),
                        section.sh_size);
        }

        for (size_t rel = 0; rel < sections.size(); ++rel) {
            const Elf64_Shdr& rela = sections[rel];
            if (rela.sh_type != SHT_RELA || is_mercury(names[rel]) ||
                rela.sh_info != index) {
                continue;
            }
            if (rela.sh_entsize != sizeof(Elf64_Rela)) {
                return fail(error, "unexpected relocation entry size");
            }
            const size_t count = rela.sh_size / sizeof(Elf64_Rela);
            for (size_t entry = 0; entry < count; ++entry) {
                Elf64_Rela relocation = {};
                reader.read(rela.sh_offset + entry * sizeof(Elf64_Rela), &relocation);
                const uint32_t type = ELF64_R_TYPE(relocation.r_info);
                const uint32_t symbol = ELF64_R_SYM(relocation.r_info);
                if (type != kRelocCuda64) {
                    return fail(error, "unsupported constant-bank relocation type");
                }
                if (symbol >= symbols.size() ||
                    symbols[symbol].st_shndx != global_init_index) {
                    return fail(error, "relocation does not target .nv.global.init");
                }
                if (relocation.r_offset + sizeof(uint64_t) > section.sh_size) {
                    return fail(error, "relocation outside its constant bank");
                }
                bank_image.global_va_relocations.push_back(
                    static_cast<uint32_t>(relocation.r_offset));
            }
        }
        result.constant_banks.push_back(std::move(bank_image));
    }

    size_t kernel_symbol = 0;
    for (size_t index = 0; index < symbols.size(); ++index) {
        if (symbol_name(symbols[index]) == result.name &&
            symbols[index].st_shndx == text_index) {
            kernel_symbol = index;
            break;
        }
    }
    if (kernel_symbol == 0) {
        return fail(error, "kernel symbol not found");
    }

    for (size_t index = 0; index < sections.size(); ++index) {
        if (names[index] != ".nv.info" || is_mercury(names[index])) {
            continue;
        }
        std::vector<NvInfoEntry> entries;
        if (!parse_nv_info(reader.at(sections[index].sh_offset),
                           sections[index].sh_size,
                           &entries,
                           error)) {
            return false;
        }
        for (const NvInfoEntry& entry : entries) {
            if (entry.attribute != kAttrRegCount || entry.size != 8) {
                continue;
            }
            uint32_t symbol = 0;
            uint32_t count = 0;
            std::memcpy(&symbol, entry.data, sizeof(symbol));
            std::memcpy(&count, entry.data + 4, sizeof(count));
            if (symbol == kernel_symbol) {
                result.reg_count = count;
            }
        }
    }

    const std::string info_name = ".nv.info." + result.name;
    size_t info_index = 0;
    for (size_t index = 0; index < sections.size(); ++index) {
        if (names[index] == info_name && !is_mercury(names[index])) {
            info_index = index;
            break;
        }
    }
    if (info_index == 0) {
        return fail(error, "kernel .nv.info section not found");
    }
    std::vector<NvInfoEntry> entries;
    if (!parse_nv_info(reader.at(sections[info_index].sh_offset),
                       sections[info_index].sh_size,
                       &entries,
                       error)) {
        return false;
    }

    bool have_param_cbank = false;
    for (const NvInfoEntry& entry : entries) {
        switch (entry.attribute) {
            case kAttrParamCbank: {
                if (entry.size != 8) {
                    return fail(error, "unexpected EIATTR_PARAM_CBANK size");
                }
                uint32_t packed = 0;
                std::memcpy(&packed, entry.data + 4, sizeof(packed));
                result.param_const_offset = packed & 0xffff;
                result.param_size = packed >> 16;
                have_param_cbank = true;
                break;
            }
            case kAttrCbankParamSize:
                result.param_size = entry.immediate;
                break;
            case kAttrKparamInfo: {
                if (entry.size != 12) {
                    return fail(error, "unexpected EIATTR_KPARAM_INFO size");
                }
                uint16_t ordinal = 0;
                uint16_t offset = 0;
                uint32_t packed = 0;
                std::memcpy(&ordinal, entry.data + 4, sizeof(ordinal));
                std::memcpy(&offset, entry.data + 6, sizeof(offset));
                std::memcpy(&packed, entry.data + 8, sizeof(packed));
                KernelParam param;
                param.ordinal = ordinal;
                param.offset = offset;
                param.size = (packed >> 18) & 0x3fff;
                result.params.push_back(param);
                break;
            }
            case kAttrMaxStackSize:
                break;
            default:
                break;
        }
    }
    if (!have_param_cbank) {
        return fail(error, "kernel has no EIATTR_PARAM_CBANK");
    }
    if (result.reg_count == 0) {
        return fail(error, "kernel has no register count");
    }

    for (size_t i = 0; i + 1 < result.params.size(); ++i) {
        for (size_t j = i + 1; j < result.params.size(); ++j) {
            if (result.params[j].ordinal < result.params[i].ordinal) {
                std::swap(result.params[i], result.params[j]);
            }
        }
    }

    *out = std::move(result);
    return true;
}

}
