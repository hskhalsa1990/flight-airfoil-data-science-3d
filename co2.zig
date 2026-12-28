const std = @import("std");

pub fn co2Tonnes(miles: f64) f64 {
    return miles * 1.609344 * 3.0 * (12.0 * 44.01 / 170.34) / 1000.0;
}

pub fn main() void {
    std.debug.print("{d:.2}\n", .{co2Tonnes(1000)});
}
