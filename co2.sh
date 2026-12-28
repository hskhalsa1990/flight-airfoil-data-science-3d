#!/usr/bin/env bash
awk 'BEGIN { printf "%.2f\n", 1000 * 1.609344 * 3.0 * (12 * 44.01 / 170.34) / 1000 }'
