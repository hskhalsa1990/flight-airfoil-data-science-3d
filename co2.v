import os

fn main() {
	miles := if os.args.len > 1 { os.args[1].f64() } else { 1000.0 }
	tonnes := miles * 1.609344 * 3.0 * (12 * 44.01 / 170.34) / 1000
	println('${tonnes:.2f}')
}
