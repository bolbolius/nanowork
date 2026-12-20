package main

import (
	"fmt"
	"os"
	"runtime"
	"strings"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// OpenCL 1.2 subset needed for work_1 hashing, loaded at runtime with purego
// so the binary keeps working without cgo or an OpenCL SDK at build time.

const (
	clSuccess        = 0
	clDeviceNotFound = -1

	clTrue = 1

	clDeviceTypeGPU = 4

	clPlatformName           = 0x0902
	clDeviceName             = 0x102B
	clDeviceVendor           = 0x102C
	clDeviceMaxCUs           = 0x1002
	clDeviceMaxClock         = 0x100C
	clDeviceGlobalMem        = 0x101F
	clDeviceMaxWorkGroupSize = 0x1004
	clDeviceMaxWorkItemSizes = 0x1005

	clProgramBuildLog = 0x1183

	clKernelWorkGroupSize                  = 0x11B0
	clKernelPreferredWorkGroupSizeMultiple = 0x11B3
	clKernelLocalMemSize                   = 0x11B6
	clKernelPrivateMemSize                 = 0x11B7

	clMemWriteOnly = 1 << 1
	clMemReadOnly  = 1 << 2

	clBlocking = 1
)

type clAPI struct {
	getPlatformIDs          func(numEntries uint32, platforms []uintptr, numPlatforms *uint32) int32
	getPlatformInfo         func(platform uintptr, paramName uint32, paramValueSize uintptr, paramValue unsafe.Pointer, sizeRet *uintptr) int32
	getDeviceIDs            func(platform uintptr, deviceType uint64, numEntries uint32, devices []uintptr, numDevices *uint32) int32
	getDeviceInfo           func(device uintptr, paramName uint32, paramValueSize uintptr, paramValue unsafe.Pointer, sizeRet *uintptr) int32
	createContext           func(properties unsafe.Pointer, numDevices uint32, devices []uintptr, pfnNotify unsafe.Pointer, userData unsafe.Pointer, errcode *int32) uintptr
	createCommandQueue      func(context uintptr, device uintptr, properties uint64, errcode *int32) uintptr
	createProgramWithSource func(context uintptr, count uint32, strings []uintptr, lengths []uintptr, errcode *int32) uintptr
	buildProgram            func(program uintptr, numDevices uint32, deviceList []uintptr, options string, pfnNotify unsafe.Pointer, userData unsafe.Pointer) int32
	getProgramBuildInfo     func(program uintptr, device uintptr, paramName uint32, paramValueSize uintptr, paramValue unsafe.Pointer, sizeRet *uintptr) int32
	createKernel            func(program uintptr, kernelName string, errcode *int32) uintptr
	getKernelWorkGroupInfo  func(kernel uintptr, device uintptr, paramName uint32, paramValueSize uintptr, paramValue unsafe.Pointer, sizeRet *uintptr) int32
	setKernelArg            func(kernel uintptr, argIndex uint32, argSize uintptr, argValue unsafe.Pointer) int32
	createBuffer            func(context uintptr, flags uint64, size uintptr, hostPtr unsafe.Pointer, errcode *int32) uintptr
	enqueueWriteBuffer      func(queue uintptr, buffer uintptr, blocking uint32, offset uintptr, size uintptr, ptr unsafe.Pointer, numEvents uint32, eventWaitList unsafe.Pointer, event unsafe.Pointer) int32
	enqueueReadBuffer       func(queue uintptr, buffer uintptr, blocking uint32, offset uintptr, size uintptr, ptr unsafe.Pointer, numEvents uint32, eventWaitList unsafe.Pointer, event unsafe.Pointer) int32
	enqueueNDRangeKernel    func(queue uintptr, kernel uintptr, workDim uint32, globalWorkOffset unsafe.Pointer, globalWorkSize unsafe.Pointer, localWorkSize unsafe.Pointer, numEvents uint32, eventWaitList unsafe.Pointer, event unsafe.Pointer) int32
	finish                  func(queue uintptr) int32
	releaseMemObject        func(mem uintptr) int32
	releaseKernel           func(kernel uintptr) int32
	releaseProgram          func(program uintptr) int32
	releaseCommandQueue     func(queue uintptr) int32
	releaseContext          func(context uintptr) int32
}

var (
	clOnce sync.Once
	clErr  error
	cl     clAPI
)

func initCL() error {
	clOnce.Do(func() {
		lib, err := openclOpen()
		if err != nil {
			clErr = err
			return
		}
		clErr = cl.bind(lib)
	})
	return clErr
}

func (a *clAPI) bind(lib openclLibrary) error {
	reg := func(name string, fptr any) error {
		sym, err := lib.sym(name)
		if err != nil {
			return fmt.Errorf("opencl: %s: %w", name, err)
		}
		purego.RegisterFunc(fptr, sym)
		return nil
	}
	for _, r := range []struct {
		name string
		fptr any
	}{
		{"clGetPlatformIDs", &a.getPlatformIDs},
		{"clGetPlatformInfo", &a.getPlatformInfo},
		{"clGetDeviceIDs", &a.getDeviceIDs},
		{"clGetDeviceInfo", &a.getDeviceInfo},
		{"clCreateContext", &a.createContext},
		{"clCreateCommandQueue", &a.createCommandQueue},
		{"clCreateProgramWithSource", &a.createProgramWithSource},
		{"clBuildProgram", &a.buildProgram},
		{"clGetProgramBuildInfo", &a.getProgramBuildInfo},
		{"clCreateKernel", &a.createKernel},
		{"clGetKernelWorkGroupInfo", &a.getKernelWorkGroupInfo},
		{"clSetKernelArg", &a.setKernelArg},
		{"clCreateBuffer", &a.createBuffer},
		{"clEnqueueWriteBuffer", &a.enqueueWriteBuffer},
		{"clEnqueueReadBuffer", &a.enqueueReadBuffer},
		{"clEnqueueNDRangeKernel", &a.enqueueNDRangeKernel},
		{"clFinish", &a.finish},
		{"clReleaseMemObject", &a.releaseMemObject},
		{"clReleaseKernel", &a.releaseKernel},
		{"clReleaseProgram", &a.releaseProgram},
		{"clReleaseCommandQueue", &a.releaseCommandQueue},
		{"clReleaseContext", &a.releaseContext},
	} {
		if err := reg(r.name, r.fptr); err != nil {
			return err
		}
	}
	return nil
}

var clErrorNames = map[int32]string{
	-1:  "CL_DEVICE_NOT_FOUND",
	-2:  "CL_DEVICE_NOT_AVAILABLE",
	-3:  "CL_COMPILER_NOT_AVAILABLE",
	-4:  "CL_MEM_OBJECT_ALLOCATION_FAILURE",
	-5:  "CL_OUT_OF_RESOURCES",
	-6:  "CL_OUT_OF_HOST_MEMORY",
	-11: "CL_BUILD_PROGRAM_FAILURE",
	-30: "CL_INVALID_VALUE",
	-31: "CL_INVALID_DEVICE_TYPE",
	-32: "CL_INVALID_PLATFORM",
	-33: "CL_INVALID_DEVICE",
	-34: "CL_INVALID_CONTEXT",
	-35: "CL_INVALID_QUEUE_PROPERTIES",
	-36: "CL_INVALID_COMMAND_QUEUE",
	-37: "CL_INVALID_HOST_PTR",
	-38: "CL_INVALID_MEM_OBJECT",
	-44: "CL_INVALID_PROGRAM",
	-45: "CL_INVALID_PROGRAM_EXECUTABLE",
	-46: "CL_INVALID_KERNEL_NAME",
	-47: "CL_INVALID_KERNEL_DEFINITION",
	-48: "CL_INVALID_KERNEL",
	-49: "CL_INVALID_ARG_INDEX",
	-50: "CL_INVALID_ARG_VALUE",
	-51: "CL_INVALID_ARG_SIZE",
	-52: "CL_INVALID_KERNEL_ARGS",
	-53: "CL_INVALID_WORK_DIMENSION",
	-54: "CL_INVALID_WORK_GROUP_SIZE",
	-55: "CL_INVALID_WORK_ITEM_SIZE",
	-56: "CL_INVALID_GLOBAL_OFFSET",
	-57: "CL_INVALID_EVENT_WAIT_LIST",
	-61: "CL_INVALID_OPERATION",
	-64: "CL_INVALID_BUFFER_SIZE",
	-65: "CL_INVALID_GLOBAL_WORK_SIZE",
}

func clError(op string, code int32) error {
	name := clErrorNames[code]
	if name == "" {
		name = fmt.Sprintf("error %d", code)
	}
	return fmt.Errorf("opencl: %s: %s", op, name)
}

// rusticl exposes only drivers named in RUSTICL_ENABLE. When the variable is
// unset, build the list from the Mesa drivers installed on this machine.
func prepareRusticl() {
	if runtime.GOOS != "linux" || os.Getenv("RUSTICL_ENABLE") != "" {
		return
	}
	dirs := []string{
		"/usr/lib/dri",
		"/usr/lib64/dri",
		"/usr/lib/x86_64-linux-gnu/dri",
		"/usr/lib/aarch64-linux-gnu/dri",
	}
	seen := map[string]bool{}
	var names []string
	for _, dir := range dirs {
		entries, err := os.ReadDir(dir)
		if err != nil {
			continue
		}
		for _, e := range entries {
			n := e.Name()
			if !strings.HasSuffix(n, "_dri.so") {
				continue
			}
			name := strings.TrimSuffix(n, "_dri.so")
			// Translation layers only duplicate native GPU devices.
			if name == "zink" || name == "d3d12" {
				continue
			}
			if !seen[name] {
				seen[name] = true
				names = append(names, name)
			}
		}
	}
	if len(names) > 0 {
		os.Setenv("RUSTICL_ENABLE", strings.Join(names, ","))
	}
}

func clString(obj uintptr, param uint32, get func(uintptr, uint32, uintptr, unsafe.Pointer, *uintptr) int32) (string, error) {
	var size uintptr
	if rc := get(obj, param, 0, nil, &size); rc != clSuccess {
		return "", clError("clGetInfo", rc)
	}
	if size == 0 {
		return "", nil
	}
	buf := make([]byte, size)
	if rc := get(obj, param, size, unsafe.Pointer(&buf[0]), nil); rc != clSuccess {
		return "", clError("clGetInfo", rc)
	}
	return strings.TrimRight(string(buf), "\x00"), nil
}

func clUint32(obj uintptr, param uint32, get func(uintptr, uint32, uintptr, unsafe.Pointer, *uintptr) int32) (uint32, error) {
	var v uint32
	if rc := get(obj, param, unsafe.Sizeof(v), unsafe.Pointer(&v), nil); rc != clSuccess {
		return 0, clError("clGetInfo", rc)
	}
	return v, nil
}

func clUint64(obj uintptr, param uint32, get func(uintptr, uint32, uintptr, unsafe.Pointer, *uintptr) int32) (uint64, error) {
	var v uint64
	if rc := get(obj, param, unsafe.Sizeof(v), unsafe.Pointer(&v), nil); rc != clSuccess {
		return 0, clError("clGetInfo", rc)
	}
	return v, nil
}

func clSize(obj uintptr, param uint32, get func(uintptr, uint32, uintptr, unsafe.Pointer, *uintptr) int32) (uintptr, error) {
	var v uintptr
	if rc := get(obj, param, unsafe.Sizeof(v), unsafe.Pointer(&v), nil); rc != clSuccess {
		return 0, clError("clGetInfo", rc)
	}
	return v, nil
}
