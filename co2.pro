:- initialization(main).
main :- T is 1000 * 1.609344 * 3.0 * (12 * 44.01 / 170.34) / 1000, format("~2f~n", [T]), halt.
