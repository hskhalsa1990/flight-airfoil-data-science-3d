import ballerina/io;

public function main() {
    float t = 1000.0 * 1.609344 * 3.0 * (12.0 * 44.01 / 170.34) / 1000.0;
    io:println(t.toFixedString(2));
}
