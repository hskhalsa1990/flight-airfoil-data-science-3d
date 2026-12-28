export function co2Tonnes(miles: f64): f64 {
  return miles * 1.609344 * 3.0 * (12.0 * 44.01 / 170.34) / 1000.0;
}
