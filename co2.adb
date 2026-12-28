with Ada.Text_IO; use Ada.Text_IO;
procedure Co2 is
   package IO is new Ada.Text_IO.Float_IO (Long_Float);
   T : constant Long_Float := 1000.0 * 1.609344 * 3.0 * (12.0 * 44.01 / 170.34) / 1000.0;
begin
   IO.Put (T, Fore => 1, Aft => 2, Exp => 0);
   New_Line;
end Co2;
