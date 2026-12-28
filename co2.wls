#!/usr/bin/env wolframscript
miles = If[Length[$ScriptCommandLine] > 1, ToExpression[$ScriptCommandLine[[2]]], 1000];
tonnes = miles*1.609344*3.0*(12*44.01/170.34)/1000;
Print[NumberForm[tonnes, {10, 2}]]
