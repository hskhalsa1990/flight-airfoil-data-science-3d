void main (string[] args) {
    double miles = args.length > 1 ? double.parse (args[1]) : 1000.0;
    double tonnes = miles * 1.609344 * 3.0 * (12 * 44.01 / 170.34) / 1000;
    print ("%.2f\n", tonnes);
}
