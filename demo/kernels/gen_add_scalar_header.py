#!/usr/bin/env python3

import argparse
import os
from dataclasses import dataclass
import pathlib
import re
import struct
import subprocess
import sys


CUOBJDUMP = os.environ.get("CUOBJDUMP", "cuobjdump")

SHT_SYMTAB = 2
SHT_RELA = 4
SHT_REL = 9

R_CUDA_64 = 0x02
R_CUDA_ABS32_LO_32 = 0x38
R_CUDA_ABS32_HI_32 = 0x39


@dataclass(frozen=True)
class ElfSection:
    index: int
    name: str
    type: int
    flags: int
    offset: int
    size: int
    link: int
    info: int
    addralign: int
    entsize: int
    data: bytes


@dataclass(frozen=True)
class ElfSymbol:
    index: int
    name: str
    value: int
    size: int
    info: int
    other: int
    section_index: int


@dataclass(frozen=True)
class ElfRelocation:
    section_name: str
    target_section_name: str
    offset: int
    type: int
    symbol: ElfSymbol
    addend: int | None


@dataclass(frozen=True)
class CubinElf:
    sections: list[ElfSection]
    symbols: list[ElfSymbol]
    relocations: list[ElfRelocation]

    def section_by_name(self, name: str) -> ElfSection | None:
        for section in self.sections:
            if section.name == name:
                return section
        return None


def fail(message: str) -> "NoReturn":
    raise RuntimeError(message)


def run_cuobjdump(*args: str) -> str:
    try:
        return subprocess.check_output([CUOBJDUMP, *args], text=True, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as exc:
        output = exc.output.strip()
        fail(f"cuobjdump {' '.join(args)} failed: {output}")
    except OSError as exc:
        fail(f"cannot run {CUOBJDUMP!r}: {exc}; set CUOBJDUMP or add CUDA bin to PATH")


def parse_resource_usage(text: str, symbol: str) -> int:
    current_symbol = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        function_match = re.match(r"Function\s+(\S+):$", line)
        if function_match:
            current_symbol = function_match.group(1)
            continue
        if current_symbol != symbol:
            continue
        reg_match = re.search(r"\bREG:(\d+)\b", line)
        if reg_match:
            return int(reg_match.group(1))
    fail(f"could not find REG count for function {symbol!r}")


def is_section_header(line: str) -> bool:
    return line.startswith(".") and " " not in line and "\t" not in line


def find_section_lines(text: str, section_name: str) -> list[str]:
    lines = text.splitlines()
    for index, raw_line in enumerate(lines):
        if raw_line.strip() != section_name:
            continue
        body = []
        for candidate in lines[index + 1:]:
            stripped = candidate.strip()
            if stripped and is_section_header(stripped):
                break
            body.append(candidate)
        return body
    fail(f"could not find {section_name} body in cuobjdump --dump-elf output")


def parse_attribute_entries(section_lines: list[str]) -> list[dict[str, str]]:
    entries = []
    current: dict[str, str] | None = None
    for raw_line in section_lines:
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("<") and line.endswith(">"):
            if current:
                entries.append(current)
            current = {}
            continue
        if current is None:
            if line.startswith("Attribute:"):
                current = {}
            else:
                continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        if key.strip() == "Attribute" and current:
            entries.append(current)
            current = {}
        current[key.strip()] = value.strip()
    if current:
        entries.append(current)
    return entries


def parse_kparam_value(value: str) -> dict[str, int]:
    parsed: dict[str, int] = {}
    for key in ("Index", "Ordinal", "Offset", "Size"):
        match = re.search(rf"{key}\s*:\s*0x([0-9a-fA-F]+)", value)
        if match:
            parsed[key.lower()] = int(match.group(1), 16)
    return parsed


def parse_elf_metadata(text: str, symbol: str, barrier_count: int | None = None) -> dict[str, int]:
    info_lines = find_section_lines(text, f".nv.info.{symbol}")
    info_entries = parse_attribute_entries(info_lines)

    param_size = None
    param_const_offset = None
    kparams: list[dict[str, int]] = []
    for entry in info_entries:
        attribute = entry.get("Attribute")
        value = entry.get("Value", "")
        if attribute == "EIATTR_PARAM_CBANK":
            numbers = re.findall(r"0x([0-9a-fA-F]+)", value)
            if len(numbers) >= 2:
                param_const_offset = int(numbers[-1], 16) & 0xFFFF
        elif attribute == "EIATTR_CBANK_PARAM_SIZE":
            size_match = re.search(r"0x([0-9a-fA-F]+)", value)
            if size_match:
                param_size = int(size_match.group(1), 16)
        elif attribute == "EIATTR_KPARAM_INFO":
            parsed = parse_kparam_value(value)
            if {"ordinal", "offset", "size"} <= parsed.keys():
                kparams.append(parsed)

    if param_const_offset is None:
        fail(f"could not find EIATTR_PARAM_CBANK for function {symbol!r}")
    if param_size is None:
        fail(f"could not find EIATTR_CBANK_PARAM_SIZE for function {symbol!r}")
    if not kparams:
        fail(f"could not find EIATTR_KPARAM_INFO for function {symbol!r}")

    text_lines = find_section_lines(text, f".text.{symbol}")
    for raw_line in text_lines:
        line = raw_line.strip()
        barrier_match = re.search(r"\bbar\s*=\s*(\d+)\b", line)
        if barrier_match:
            actual = int(barrier_match.group(1))
            if barrier_count is not None and barrier_count != actual:
                fail("explicit barrier count disagrees with cubin metadata")
            barrier_count = actual
            break
    if barrier_count is None:
        fail(f"could not find barrier metadata for function {symbol!r}")

    out_param = max(kparams, key=lambda item: item["ordinal"])
    return {
        "param_size": param_size,
        "param_const_offset": param_const_offset,
        "barrier_count": barrier_count,
        "out_param_offset": out_param["offset"],
    }


def read_c_string(table: bytes, offset: int) -> str:
    if offset == 0:
        return ""
    if offset >= len(table):
        fail("string table offset is out of range")
    end = table.find(b"\x00", offset)
    if end < 0:
        fail("unterminated string table entry")
    return table[offset:end].decode("ascii")


def read_cubin_elf(cubin_path: pathlib.Path) -> CubinElf:
    data = cubin_path.read_bytes()
    if len(data) < 64 or data[:4] != b"\x7fELF":
        fail(f"{cubin_path} is not an ELF cubin")
    if data[4] != 2 or data[5] != 1:
        fail("only 64-bit little-endian cubins are supported")

    e_shoff, = struct.unpack_from("<Q", data, 0x28)
    e_shentsize, = struct.unpack_from("<H", data, 0x3A)
    e_shnum, = struct.unpack_from("<H", data, 0x3C)
    e_shstrndx, = struct.unpack_from("<H", data, 0x3E)

    if e_shoff == 0 or e_shentsize == 0 or e_shnum == 0:
        fail("cubin has no section table")
    if e_shentsize < 64:
        fail(f"unexpected ELF section header size: {e_shentsize}")
    if e_shstrndx >= e_shnum:
        fail("invalid section string table index in cubin")
    if e_shoff + e_shentsize * e_shnum > len(data):
        fail("section header table exceeds cubin size")

    def read_section_header(index: int) -> tuple[int, int, int, int, int, int, int, int, int, int]:
        base = e_shoff + index * e_shentsize
        if base + 64 > len(data):
            fail("section header table is truncated")
        return struct.unpack_from("<IIQQQQIIQQ", data, base)

    _, _, _, _, shstr_offset, shstr_size, _, _, _, _ = read_section_header(e_shstrndx)
    shstr = data[shstr_offset:shstr_offset + shstr_size]
    if len(shstr) != shstr_size:
        fail("section name string table is truncated")

    sections: list[ElfSection] = []
    for index in range(e_shnum):
        (sh_name, sh_type, sh_flags, _sh_addr, sh_offset, sh_size,
         sh_link, sh_info, sh_addralign, sh_entsize) = read_section_header(index)
        name = read_c_string(shstr, sh_name)
        section = data[sh_offset:sh_offset + sh_size]
        if len(section) != sh_size:
            fail(f"section {name} is truncated in {cubin_path}")
        sections.append(ElfSection(
            index=index,
            name=name,
            type=sh_type,
            flags=sh_flags,
            offset=sh_offset,
            size=sh_size,
            link=sh_link,
            info=sh_info,
            addralign=sh_addralign,
            entsize=sh_entsize,
            data=section,
        ))

    symbols_by_table: dict[int, list[ElfSymbol]] = {}
    symbols: list[ElfSymbol] = []
    for section in sections:
        if section.type != SHT_SYMTAB:
            continue
        if section.link >= len(sections):
            fail(f"symbol table {section.name} has invalid string table link")
        strtab = sections[section.link].data
        entsize = section.entsize or 24
        if entsize != 24 or section.size % entsize != 0:
            fail(f"unsupported symbol table layout in {section.name}")
        table_symbols: list[ElfSymbol] = []
        for sym_index, offset in enumerate(range(0, section.size, entsize)):
            st_name, st_info, st_other, st_shndx, st_value, st_size = \
                struct.unpack_from("<IBBHQQ", section.data, offset)
            symbol = ElfSymbol(
                index=sym_index,
                name=read_c_string(strtab, st_name),
                value=st_value,
                size=st_size,
                info=st_info,
                other=st_other,
                section_index=st_shndx,
            )
            table_symbols.append(symbol)
            symbols.append(symbol)
        symbols_by_table[section.index] = table_symbols

    default_symbols = next(iter(symbols_by_table.values()), None)
    relocations: list[ElfRelocation] = []
    for section in sections:
        if section.type not in (SHT_REL, SHT_RELA):
            continue
        if section.info >= len(sections):
            fail(f"relocation section {section.name} has invalid target section")
        target_section = sections[section.info]
        table_symbols = symbols_by_table.get(section.link, default_symbols)
        if table_symbols is None:
            fail(f"relocation section {section.name} has no symbol table")
        entsize = section.entsize or (16 if section.type == SHT_REL else 24)
        expected_entsize = 16 if section.type == SHT_REL else 24
        if entsize != expected_entsize or section.size % entsize != 0:
            fail(f"unsupported relocation table layout in {section.name}")
        for offset in range(0, section.size, entsize):
            if section.type == SHT_REL:
                r_offset, r_info = struct.unpack_from("<QQ", section.data, offset)
                r_addend = None
            else:
                r_offset, r_info, r_addend = struct.unpack_from("<QQq", section.data, offset)
            symbol_index = r_info >> 32
            relocation_type = r_info & 0xFFFFFFFF
            if symbol_index >= len(table_symbols):
                fail(f"relocation in {section.name} references invalid symbol index")
            relocations.append(ElfRelocation(
                section_name=section.name,
                target_section_name=target_section.name,
                offset=r_offset,
                type=relocation_type,
                symbol=table_symbols[symbol_index],
                addend=r_addend,
            ))

    return CubinElf(sections=sections, symbols=symbols, relocations=relocations)


def words_from_bytes(blob: bytes) -> list[int]:
    if len(blob) % 4 != 0:
        fail("kernel text section size is not a multiple of 4 bytes")
    return [value[0] for value in struct.iter_unpack("<I", blob)]


def extract_section_bytes_from_elf(cubin: CubinElf, section_name: str) -> bytes:
    section = cubin.section_by_name(section_name)
    if section is None:
        fail(f"missing {section_name} in cubin")
    return section.data


def optional_section_bytes_from_elf(cubin: CubinElf, section_name: str) -> bytes:
    section = cubin.section_by_name(section_name)
    return b"" if section is None else section.data


def cuda_relocation_name(relocation_type: int) -> str:
    if relocation_type == R_CUDA_64:
        return "R_CUDA_64"
    if relocation_type == R_CUDA_ABS32_LO_32:
        return "R_CUDA_ABS32_LO_32"
    if relocation_type == R_CUDA_ABS32_HI_32:
        return "R_CUDA_ABS32_HI_32"
    return f"R_CUDA_UNKNOWN_{relocation_type}"


def symbol_section_name(cubin: CubinElf, symbol: ElfSymbol) -> str:
    if symbol.section_index < len(cubin.sections):
        return cubin.sections[symbol.section_index].name
    return ""


def text_relocations_from_elf(cubin: CubinElf, symbol: str) -> list[tuple[int, str]]:
    target_section = f".text.{symbol}"
    expected_global_symbol = f"g_{symbol}_bias"
    relocations: list[tuple[int, str]] = []
    for relocation in cubin.relocations:
        if relocation.target_section_name != target_section:
            continue
        if relocation.symbol.name != expected_global_symbol:
            fail(
                f"unsupported text relocation target: {relocation.symbol.name}, "
                f"expected {expected_global_symbol}"
            )
        if relocation.addend not in (None, 0):
            fail(f"unsupported RELA addend in {relocation.section_name}")
        if symbol_section_name(cubin, relocation.symbol) != ".nv.global.init":
            fail(
                f"unsupported text relocation symbol section: "
                f"{symbol_section_name(cubin, relocation.symbol)}"
            )
        if relocation.type not in (R_CUDA_ABS32_LO_32, R_CUDA_ABS32_HI_32):
            fail(
                f"unsupported text relocation type in {relocation.section_name}: "
                f"{cuda_relocation_name(relocation.type)}"
            )
        relocations.append((relocation.offset, cuda_relocation_name(relocation.type)))
    return sorted(relocations)


def find_constant_bank_sections_from_elf(cubin: CubinElf) -> list[tuple[int, str, bytes]]:
    sections: list[tuple[int, str, bytes]] = []
    for section in cubin.sections:
        match = re.fullmatch(r"\.nv\.constant([0-9]+)(?:\..*)?", section.name)
        if not match:
            continue
        bank = int(match.group(1), 10)
        if bank == 0 or not section.data:
            continue
        sections.append((bank, section.name, section.data))
    return sorted(sections, key=lambda item: item[0])


def constant_relocations_from_elf(
    cubin: CubinElf,
    section_name: str,
    expected_global_symbol: str,
) -> list[tuple[int, str]]:
    relocations: list[tuple[int, str]] = []
    for relocation in cubin.relocations:
        if relocation.target_section_name != section_name:
            continue
        if relocation.symbol.name != expected_global_symbol:
            fail(
                f"unsupported relocation target in {section_name}: "
                f"{relocation.symbol.name}, expected {expected_global_symbol}"
            )
        if relocation.addend not in (None, 0):
            fail(f"unsupported RELA addend in {relocation.section_name}")
        if symbol_section_name(cubin, relocation.symbol) != ".nv.global.init":
            fail(
                f"unsupported constant relocation symbol section in {section_name}: "
                f"{symbol_section_name(cubin, relocation.symbol)}"
            )
        if relocation.type != R_CUDA_64:
            fail(
                f"unsupported relocation in {section_name}: "
                f"{cuda_relocation_name(relocation.type)}"
            )
        relocations.append((relocation.offset, cuda_relocation_name(relocation.type)))
    return sorted(relocations)


def emit_byte_array(lines: list[str], name: str, data: bytes) -> None:
    lines.append(f"static const uint8_t {name}[] = {{")
    for index in range(0, len(data), 12):
        chunk = data[index:index + 12]
        lines.append("    " + " ".join(f"0x{byte:02x}," for byte in chunk))
    lines.extend(["};", ""])


def emit_header(output_path: pathlib.Path, symbol: str, code_words: list[int],
                global_init_words: list[int], text_relocations: list[tuple[int, str]],
                constant_banks: list[tuple[int, bytes, list[tuple[int, str]]]],
                reg_count: int, barrier_count: int, param_size: int,
                param_const_offset: int, out_param_offset: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "namespace rm_add_demo {",
        "",
        f"static const uint32_t g_{symbol}_code[] = {{",
    ]
    lines.extend(f"    0x{word:08x}," for word in code_words)
    lines.extend(["};", ""])

    if global_init_words:
        lines.append(f"static const uint32_t g_{symbol}_global_init[] = {{")
        lines.extend(f"    0x{word:08x}," for word in global_init_words)
        lines.extend(["};", ""])

    if text_relocations:
        lines.append(f"static const TextRelocation g_{symbol}_text_relocations[] = {{")
        for offset, kind in text_relocations:
            enum_name = "kAbs32Lo32" if kind.endswith("LO_32") else "kAbs32Hi32"
            lines.append(f"    {{0x{offset:x}, TextRelocationKind::{enum_name}}},")
        lines.extend(["};", ""])

    for bank, data, relocations in constant_banks:
        data_name = f"g_{symbol}_constant_bank{bank}"
        emit_byte_array(lines, data_name, data)
        if relocations:
            lines.append(f"static const ConstantRelocation g_{symbol}_constant_bank{bank}_relocations[] = {{")
            for offset, kind in relocations:
                if kind != "R_CUDA_64":
                    fail(f"unsupported constant relocation kind: {kind}")
                lines.append(
                    f"    {{0x{offset:x}, ConstantRelocationKind::kGlobalInitGpuVa64}},"
                )
            lines.extend(["};", ""])

    if constant_banks:
        lines.append(f"static const ConstantBankDesc g_{symbol}_constant_banks[] = {{")
        for bank, data, relocations in constant_banks:
            reloc_name = (
                f"g_{symbol}_constant_bank{bank}_relocations"
                if relocations
                else "nullptr"
            )
            lines.append(
                f"    {{{bank}, g_{symbol}_constant_bank{bank}, {len(data)}, "
                f"{reloc_name}, {len(relocations)}}},"
            )
        lines.extend(["};", ""])

    global_init_name = f"g_{symbol}_global_init" if global_init_words else "nullptr"
    global_init_size = len(global_init_words) * 4
    reloc_name = f"g_{symbol}_text_relocations" if text_relocations else "nullptr"
    reloc_count = len(text_relocations)
    constant_banks_name = f"g_{symbol}_constant_banks" if constant_banks else "nullptr"
    constant_bank_count = len(constant_banks)
    lines.extend([
        f"static const KernelDesc k{''.join(part.capitalize() for part in symbol.split('_'))} = {{",
        f"    g_{symbol}_code,",
        f"    sizeof(g_{symbol}_code),",
        f"    {global_init_name},",
        f"    {global_init_size},",
        f"    {reloc_name},",
        f"    {reloc_count},",
        f"    {constant_banks_name},",
        f"    {constant_bank_count},",
        f"    {reg_count},",
        f"    {barrier_count},",
        f"    {param_size},",
        f"    0x{param_const_offset:x},",
        f"    {out_param_offset},",
        "};",
        "",
        "}",
        "",
    ])
    output_path.write_text("\n".join(lines), encoding="ascii")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cubin", required=True)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--barrier-count", type=int, choices=range(32),
                        help="explicit count when cuobjdump omits it; this scalar kernel uses 0")
    args = parser.parse_args()

    cubin_path = pathlib.Path(args.cubin)
    output_path = pathlib.Path(args.output)
    symbol = args.symbol
    section_name = f".text.{symbol}"

    resource_usage = run_cuobjdump("--dump-resource-usage", str(cubin_path))
    elf_dump = run_cuobjdump("--dump-elf", str(cubin_path))
    cubin = read_cubin_elf(cubin_path)

    reg_count = parse_resource_usage(resource_usage, symbol)
    metadata = parse_elf_metadata(elf_dump, symbol, args.barrier_count)
    code_words = words_from_bytes(extract_section_bytes_from_elf(cubin, section_name))
    global_init_words = words_from_bytes(optional_section_bytes_from_elf(cubin, ".nv.global.init"))
    text_relocations = text_relocations_from_elf(cubin, symbol)
    expected_global_symbol = f"g_{symbol}_bias"
    constant_banks = [
        (
            bank,
            data,
            constant_relocations_from_elf(cubin, section_name, expected_global_symbol),
        )
        for bank, section_name, data in find_constant_bank_sections_from_elf(cubin)
    ]
    emit_header(
        output_path=output_path,
        symbol=symbol,
        code_words=code_words,
        global_init_words=global_init_words,
        text_relocations=text_relocations,
        constant_banks=constant_banks,
        reg_count=reg_count,
        barrier_count=metadata["barrier_count"],
        param_size=metadata["param_size"],
        param_const_offset=metadata["param_const_offset"],
        out_param_offset=metadata["out_param_offset"],
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
