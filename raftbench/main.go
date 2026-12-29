package main

import (
	"fmt"
	"os"
)

// raftbench is the real-Raft experiment harness. Subcommands:
//
//	demo   in-process cluster (ports on loopback) to sanity-check the library
//	node   one Raft server as a separate process (optional -adaptive or -policy)
//	proxy  user-space WAN impairment in front of a node
//	run    orchestrated experiment (separate node processes + proxies)
func main() {
	if len(os.Args) < 2 {
		fmt.Fprintf(os.Stderr, "usage: raftbench <demo|node|proxy|run> [args...]\n")
		os.Exit(2)
	}
	switch os.Args[1] {
	case "demo":
		runDemo(os.Args[2:])
	case "node":
		runNode(os.Args[2:])
	case "proxy":
		runProxy(os.Args[2:])
	case "run":
		runExperiment(os.Args[2:])
	default:
		fmt.Fprintf(os.Stderr, "unknown subcommand %q\n", os.Args[1])
		os.Exit(2)
	}
}
