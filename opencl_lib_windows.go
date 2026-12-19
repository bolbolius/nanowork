//go:build windows

package main

import (
	"fmt"

	"golang.org/x/sys/windows"
)

type openclLibrary struct {
	dll *windows.LazyDLL
}

func openclOpen() (openclLibrary, error) {
	dll := windows.NewLazyDLL("OpenCL.dll")
	if err := dll.Load(); err != nil {
		return openclLibrary{}, fmt.Errorf("opencl: %w", err)
	}
	return openclLibrary{dll: dll}, nil
}

func (l openclLibrary) sym(name string) (uintptr, error) {
	p := l.dll.NewProc(name)
	if err := p.Find(); err != nil {
		return 0, err
	}
	return p.Addr(), nil
}
