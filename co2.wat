(module
  (func (export "co2_tonnes") (param $miles f64) (result f64)
    local.get $miles
    f64.const 1.609344
    f64.mul
    f64.const 3.0
    f64.mul
    f64.const 528.12
    f64.mul
    f64.const 170.34
    f64.div
    f64.const 1000
    f64.div))
