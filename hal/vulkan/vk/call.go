//go:build !(js && wasm)

package vk

import (
	"syscall"
	"unsafe"

	"github.com/go-webgpu/goffi/ffi"
	"github.com/go-webgpu/goffi/types"
)

// call is ffi.CallFunction with the arguments left on the caller's stack.
//
// ffi calls through an interface, so the compiler has to assume that args
// and every value it points at outlive the call, and it moved each
// parameter of each command to the heap: nine allocations for one
// vkCmdBindDescriptorSets, some 1500 a frame on the render thread of a
// voxel game. A thread that allocates is the one the garbage collector
// makes mark in its mark phase (16 ms of a frame, measured).
//
// The call is synchronous and goffi keeps nothing of args: it copies the
// values out before it enters the driver, and a goroutine's stack does not
// move while it is in that call. So the slice is hidden from escape
// analysis (stackSlice).
func call(cif *types.CallInterface, fn, ret unsafe.Pointer, args []unsafe.Pointer) (syscall.Errno, error) {
	return ffi.CallFunction(cif, fn, ret, stackSlice(args))
}

// stackSlice returns args as a slice the compiler does not trace back to
// args, what the runtime's noescape does for a pointer. Not inlined and
// nosplit: the address is no pointer for two instructions, and such a
// function has no point at which the stack is moved.
//
//go:nosplit
//go:noinline
func stackSlice(args []unsafe.Pointer) []unsafe.Pointer {
	addr := uintptr(unsafe.Pointer(unsafe.SliceData(args)))
	return unsafe.Slice(*(**unsafe.Pointer)(unsafe.Pointer(&addr)), len(args))
}
