// Command pnp is the Plug-and-Play entry point.
package main

import (
	"fmt"
	"github.com/IMisbahk/plug-and-play/internal/cli"
	"os"
)

func main() {
	if err := cli.New().Execute(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
