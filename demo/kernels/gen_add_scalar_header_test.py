#!/usr/bin/env python3

import pathlib
import sys


SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import gen_add_scalar_header as gen


def make_section(index: int, name: str) -> gen.ElfSection:
    return gen.ElfSection(
        index=index,
        name=name,
        type=0,
        flags=0,
        offset=0,
        size=0,
        link=0,
        info=0,
        addralign=0,
        entsize=0,
        data=b"",
    )


def test_parse_resource_usage() -> None:
    text = """
Resource usage:
 Common:
  GLOBAL:0
 Function add_scalar:
    REG:8 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:368
"""
    assert gen.parse_resource_usage(text, "add_scalar") == 8


def test_parse_metadata_with_loose_spacing() -> None:
    text = """
.nv.info.add_scalar
    <0x1>
    Attribute: EIATTR_PARAM_CBANK
    Format: EIFMT_SVAL
    Value: 0x2   0x100160
    <0x2>
    Attribute: EIATTR_CBANK_PARAM_SIZE
    Format: EIFMT_HVAL
    Value: 0x10
    <0x3>
    Attribute: EIATTR_KPARAM_INFO
    Format: EIFMT_SVAL
    Value: Index : 0x0   Ordinal : 0x2  Offset  : 0x8   Size    : 0x8
    <0x4>
    Attribute: EIATTR_KPARAM_INFO
    Format: EIFMT_SVAL
    Value: Index : 0x0   Ordinal : 0x1  Offset  : 0x4   Size    : 0x4
    <0x5>
    Attribute: EIATTR_KPARAM_INFO
    Format: EIFMT_SVAL
    Value: Index : 0x0   Ordinal : 0x0  Offset  : 0x0   Size    : 0x4

.text.add_scalar
bar = 0    reg = 8  lmem=0 smem=0
"""
    metadata = gen.parse_elf_metadata(text, "add_scalar")
    assert metadata == {
        "param_size": 16,
        "param_const_offset": 0x160,
        "barrier_count": 0,
        "out_param_offset": 8,
    }


def test_parse_metadata_requires_kparam_info_for_out_offset() -> None:
    text = """
.nv.info.add_scalar
    Attribute: EIATTR_PARAM_CBANK
    Value: 0x2 0x100160
    Attribute: EIATTR_CBANK_PARAM_SIZE
    Value: 0x10

.text.add_scalar
bar = 0 reg = 8 lmem=0 smem=0
"""
    try:
        gen.parse_elf_metadata(text, "add_scalar")
    except RuntimeError as exc:
        assert "EIATTR_KPARAM_INFO" in str(exc)
    else:
        raise AssertionError("expected parse_elf_metadata to reject missing KPARAM info")


def test_structured_text_relocations_require_global_init_symbol() -> None:
    sections = [
        make_section(0, ""),
        make_section(1, ".text.add_scalar"),
        make_section(2, ".nv.global.init"),
    ]
    symbol = gen.ElfSymbol(3, "g_add_scalar_bias", 0, 4, 0, 0, 2)
    cubin = gen.CubinElf(
        sections=sections,
        symbols=[symbol],
        relocations=[
            gen.ElfRelocation(".rel.text.add_scalar", ".text.add_scalar", 0xB0,
                              gen.R_CUDA_ABS32_LO_32, symbol, None),
            gen.ElfRelocation(".rel.text.add_scalar", ".text.add_scalar", 0xC0,
                              gen.R_CUDA_ABS32_HI_32, symbol, None),
        ],
    )
    assert gen.text_relocations_from_elf(cubin, "add_scalar") == [
        (0xB0, "R_CUDA_ABS32_LO_32"),
        (0xC0, "R_CUDA_ABS32_HI_32"),
    ]


def test_blackwell_metadata_requires_explicit_missing_barrier_count() -> None:
    text = """
.nv.info.add_scalar
    Attribute: EIATTR_PARAM_CBANK
    Value: 0xa 0x100380
    Attribute: EIATTR_CBANK_PARAM_SIZE
    Value: 0x10
    Attribute: EIATTR_KPARAM_INFO
    Value: Index : 0x0 Ordinal : 0x2 Offset : 0x8 Size : 0x8
.text.add_scalar
lmem=0 smem=0
"""
    try:
        gen.parse_elf_metadata(text, "add_scalar")
    except RuntimeError as exc:
        assert "barrier metadata" in str(exc)
    else:
        raise AssertionError("missing barrier metadata must not silently become zero")
    metadata = gen.parse_elf_metadata(text, "add_scalar", barrier_count=0)
    assert metadata["param_const_offset"] == 0x380
    assert metadata["out_param_offset"] == 8
    assert metadata["barrier_count"] == 0


def test_structured_constant_relocations_accept_cuda64() -> None:
    sections = [
        make_section(0, ""),
        make_section(1, ".nv.constant4"),
        make_section(2, ".nv.global.init"),
    ]
    symbol = gen.ElfSymbol(3, "g_add_scalar_bias", 0, 4, 0, 0, 2)
    cubin = gen.CubinElf(
        sections=sections,
        symbols=[symbol],
        relocations=[
            gen.ElfRelocation(".rel.nv.constant4", ".nv.constant4", 0,
                              gen.R_CUDA_64, symbol, None),
        ],
    )
    assert gen.constant_relocations_from_elf(
        cubin,
        ".nv.constant4",
        "g_add_scalar_bias",
    ) == [(0, "R_CUDA_64")]


def main() -> int:
    test_parse_resource_usage()
    test_parse_metadata_with_loose_spacing()
    test_parse_metadata_requires_kparam_info_for_out_offset()
    test_structured_text_relocations_require_global_init_symbol()
    test_blackwell_metadata_requires_explicit_missing_barrier_count()
    test_structured_constant_relocations_accept_cuda64()
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
