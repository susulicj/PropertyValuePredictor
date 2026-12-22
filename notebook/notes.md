# Notes

## Analiza i ciscenje podataka

Flow: **UKLANJANJE_GLUPOSTI -> PODELA NA TEST I TRENING -> HENDLOVANJE NaN -> HENDLOVANJE ASIMETRICNOSTI -> HENDLOVANJE OUTLIERA**

### NaN vrednosti

skola - dodati kolonu za flag da li jeste ili nije i van toga empirijski za rank dodati neku vecu vrednost

Ostale staviti median value.

### Asimetricnost podataka

**LAND_AREA, NEAREST_STN_DISTANCE**

Kako je **NEAREST_STN_DISTANCE** visoko korelirana sa **NEAREST_SCH_DISTANCE**, nju mozemo da probamo i da uklonimo

Za **LAND_AREA**, prvo ukloniti glupe podatke, pa onda raditi logaritamsko balansiranje. I tek onda naci outliere

### Uklanjanje vrednosti



### Outlieri

za **GARAGE**: Sve vrednosti vece od 6 su outlieri jer ih je manje od 1%. Kako su vecinom podaci smisleni, a ima ekstrema, odseci podatke za garaze vece od 20, a ostale hendlovati sa **Cap the floors** tj. setovati te vrednosti za gornju granicu. Gornja granica je 7.

Stacking MAE: 79295.76 ± 1789.01 OLD