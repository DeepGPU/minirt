#!/usr/bin/env python3
"""Compile CUDA source using an explicitly selected NVRTC, without loading libcuda."""
import argparse
import ctypes as ct
import hashlib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvrtc", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--arch", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    library = args.nvrtc.resolve(strict=True)
    api = ct.CDLL(str(library))
    api.nvrtcGetErrorString.argtypes = [ct.c_int]
    api.nvrtcGetErrorString.restype = ct.c_char_p
    api.nvrtcCreateProgram.argtypes = [ct.POINTER(ct.c_void_p), ct.c_char_p, ct.c_char_p,
                                     ct.c_int, ct.POINTER(ct.c_char_p), ct.POINTER(ct.c_char_p)]
    api.nvrtcCompileProgram.argtypes = [ct.c_void_p, ct.c_int, ct.POINTER(ct.c_char_p)]
    api.nvrtcGetProgramLogSize.argtypes = [ct.c_void_p, ct.POINTER(ct.c_size_t)]
    api.nvrtcGetProgramLog.argtypes = [ct.c_void_p, ct.c_void_p]
    api.nvrtcGetCUBINSize.argtypes = [ct.c_void_p, ct.POINTER(ct.c_size_t)]
    api.nvrtcGetCUBIN.argtypes = [ct.c_void_p, ct.c_void_p]
    api.nvrtcDestroyProgram.argtypes = [ct.POINTER(ct.c_void_p)]

    def check(status):
        if status:
            raise RuntimeError(api.nvrtcGetErrorString(status).decode())

    major, minor, program = ct.c_int(), ct.c_int(), ct.c_void_p()
    check(api.nvrtcVersion(ct.byref(major), ct.byref(minor)))
    builtins = ct.CDLL(str(library.parent / f"libnvrtc-builtins.so.{major.value}.{minor.value}"))
    source = args.source.read_bytes()
    check(api.nvrtcCreateProgram(ct.byref(program), source, args.source.name.encode(), 0, None, None))
    try:
        options = [b"--std=c++17", f"--gpu-architecture={args.arch}".encode()]
        status = api.nvrtcCompileProgram(program, len(options), (ct.c_char_p * len(options))(*options))
        size = ct.c_size_t()
        check(api.nvrtcGetProgramLogSize(program, ct.byref(size)))
        log = ct.create_string_buffer(size.value)
        check(api.nvrtcGetProgramLog(program, log))
        if log.value:
            print(log.value.decode(), end="")
        check(status)
        check(api.nvrtcGetCUBINSize(program, ct.byref(size)))
        binary = ct.create_string_buffer(size.value)
        check(api.nvrtcGetCUBIN(program, binary))
        args.output.write_bytes(binary.raw)
        print(f"NVRTC {major.value}.{minor.value}: {library}")
        print(f"source_sha256={hashlib.sha256(source).hexdigest()}")
        print(f"cubin_sha256={hashlib.sha256(binary.raw).hexdigest()}")
    finally:
        check(api.nvrtcDestroyProgram(ct.byref(program)))


if __name__ == "__main__":
    main()
