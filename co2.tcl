set miles [expr {$argc > 0 ? [lindex $argv 0] : 1000}]
puts [format %.2f [expr {$miles * 1.609344 * 3.0 * (12 * 44.01 / 170.34) / 1000}]]
