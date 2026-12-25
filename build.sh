#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -pthread main.cpp -o db
printf '%s\n' 'Build succeeded. Run ./db'
