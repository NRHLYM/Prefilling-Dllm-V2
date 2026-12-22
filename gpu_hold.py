import ctypes, sys

lib = ctypes.CDLL("libcuda.so.1")

def check(code, what):
    if code != 0:
        raise SystemExit(f"{what} failed: {code}")

PTX = b"""
.version 7.0
.target sm_80
.address_size 64
.visible .entry hold(.param .u32 n) {
    .reg .u32 %n, %i;
    .reg .f32 %x;
    .reg .pred %p;
    ld.param.u32 %n, [n];
    mov.u32 %i, 0;
    mov.f32 %x, 0f3F800000;
loop:
    add.f32 %x, %x, 0f34000000;
    add.u32 %i, %i, 1;
    setp.lt.u32 %p, %i, %n;
    @%p bra loop;
    ret;
}
"""

check(lib.cuInit(0), "cuInit")
dev = ctypes.c_int()
check(lib.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
ctx = ctypes.c_void_p()
check(lib.cuCtxCreate(ctypes.byref(ctx), 0, dev), "cuCtxCreate")
module = ctypes.c_void_p()
check(lib.cuModuleLoadData(ctypes.byref(module), PTX), "cuModuleLoadData")
fn = ctypes.c_void_p()
check(lib.cuModuleGetFunction(ctypes.byref(fn), module, b"hold"), "cuModuleGetFunction")
mem = ctypes.c_ulonglong()
check(lib.cuMemAlloc(ctypes.byref(mem), 1024 * 1024 * 1024), "cuMemAlloc")
n = ctypes.c_uint(50_000_000)
arg = ctypes.c_void_p(ctypes.addressof(n))
params = (ctypes.c_void_p * 1)(arg)
print("holding", flush=True)
while True:
    check(lib.cuLaunchKernel(fn, 216, 1, 1, 256, 1, 1, 0, None, params, None), "cuLaunchKernel")
    check(lib.cuCtxSynchronize(), "cuCtxSynchronize")
