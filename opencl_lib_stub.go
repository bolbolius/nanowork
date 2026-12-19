//go:build !(darwin || freebsd || linux || netbsd || windows)

package main

import "errors"

type openclLibrary struct{}

func openclOpen() (openclLibrary, error) {
	return openclLibrary{}, errors.New("opencl: dynamic loading not supported on this platform")
}

func (openclLibrary) sym(string) (uintptr, error) {
	return 0, errors.New("opencl: dynamic loading not supported on this platform")
}
