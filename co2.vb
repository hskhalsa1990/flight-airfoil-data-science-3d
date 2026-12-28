Module Co2
    Sub Main(args As String())
        Dim miles As Double = 1000
        If args.Length > 0 Then miles = Double.Parse(args(0), Globalization.CultureInfo.InvariantCulture)
        Dim tonnes = miles * 1.609344 * 3.0 * (12 * 44.01 / 170.34) / 1000
        Console.WriteLine(tonnes.ToString("F2", Globalization.CultureInfo.InvariantCulture))
    End Sub
End Module
