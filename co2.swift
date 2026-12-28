let miles = CommandLine.arguments.count > 1 ? Double(CommandLine.arguments[1]) ?? 1000 : 1000
let tonnes = miles * 1.609344 * 3.0 * (12 * 44.01 / 170.34) / 1000
print((tonnes * 100).rounded() / 100)
