//go:build darwin || freebsd || linux || netbsd

package main

import (
	"fmt"
	"runtime"

	"github.com/ebitengine/purego"
)

type openclLibrary struct {
	handle uintptr
}

func openclOpen() (openclLibrary, error) {
	names := []string{"libOpenCL.so.1", "libOpenCL.so"}
	if runtime.GOOS == "darwin" {
		names = []string{"/System/Library/Frameworks/OpenCL.framework/OpenCL"}
	}
	prepareRusticl()
	var last error
	for _, name := range names {
		h, err := purego.Dlopen(name, purego.RTLD_NOW|purego.RTLD_LOCAL)
		if err == nil && h != 0 {
			return openclLibrary{handle: h}, nil
		}
		last = err
	}
	return openclLibrary{}, fmt.Errorf("opencl: %w", last)
}

func (l openclLibrary) sym(name string) (uintptr, error) {
	return purego.Dlsym(l.handle, name)
}
