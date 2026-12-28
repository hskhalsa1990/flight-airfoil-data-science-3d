export function co2Tonnes(miles: number, kgPerKm = 3.0): number {
  return (miles * 1.609344 * kgPerKm * ((12 * 44.01) / 170.34)) / 1000;
}
console.log(co2Tonnes(1000).toFixed(2));
