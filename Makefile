BIN := nanowork
GO ?= go

.PHONY: build test bench serve install clean

build:
	$(GO) build -trimpath -o $(BIN) .

test:
	$(GO) test ./...

bench:
	$(GO) run . -bench

serve:
	$(GO) run . -serve

install:
	$(GO) install .

clean:
	rm -f $(BIN)
