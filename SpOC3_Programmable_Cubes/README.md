# SpOC-3: Programmable Cubes – zgjidhje me Greedy + BFS

Sfida e ESA-s (GECCO 2024 Space Optimisation Competition): https://optimise.esa.int/challenge/spoc-3-programmable-cubes/About
Kodi zyrtar dhe të dhënat: https://github.com/esa/SpOC3 (dosja `Challenge 3 Programmable Cubes`)

## 1. Problemi, shkurt

- Kemi **N kuba** në një rrjetë 3D (ISS: 148 kuba / 3 lloje, JWST: 643 / 6, Enterprise: 1472 / 10).
- Jepet konfigurimi **fillestar** (pozicionet + llojet) dhe konfigurimi **i synuar**.
- Kubat e të njëjtit lloj janë të ndërkëmbyeshëm: qeliza e synuar e llojit *t* plotësohet nga *çdo* kub i llojit *t*.
- E vetmja lëvizje: **pivotimi** – kubi rrotullohet 90° ose 180° rreth një teh të një kubi fqinj.
  Komanda = (ID e kubit, 0–5): 0/1 = kundër/sipas akrepave në rrafshin x-y, 2/3 në y-z, 4/5 në x-z.
- Një lëvizje është e ligjshme vetëm nëse:
  1. heqja e kubit **nuk e ndan** grupin në dy pjesë (kubi nuk është "articulation point"),
  2. kubi **nuk përplaset** gjatë rrotullimit dhe **ngjitet** me një kub tjetër në fund
     (kontrollohet me një model 5×5 qelizash rreth kubit, në rrafshin e rrotullimit).
- Kromozomi: `[c0, m0, c1, m1, ..., -1]`. Komandat e paligjshme injorohen, por **numërohen**.

**Fitness** (më i vogël = më mirë, ideali −1):

    F(x) = 0.9 · C(x)/N + 0.1 · (1 − L(x)/Lmax)
    f(x) = −(F(x) − F0) / (1 − F0)

C = kuba në vend të saktë, L = numri i komandave, Lmax = 6 000 / 30 000 / 100 000.
Pra objektivi kryesor është numri i kubave të saktë; numri i komandave është sekondar (vetëm 10%).

## 2. Ideja e algoritmit

Vëzhgimi kyç: nëse e mbajmë **pjesën tjetër të grupit të palëvizur**, lëvizjet e lejuara të *një* kubi
formojnë një graf mbi qelizat bosh rreth sipërfaqes. Rruga më e shkurtër e një kubi drejt një qelize
gjendet me **BFS**. Kështu problemi i madh kthehet në shumë probleme të vogla "çoje këtë kub atje".

Çdo iteracion:

| Hapi | Çfarë bën | Kur |
|---|---|---|
| 0. Articulation points | Algoritmi i Tarjan-it gjen kubat që NUK mund të lëvizin (do ta ndanin grupin). | gjithmonë |
| 1. **Mbushje** | Për çdo lloj *t*: BFS e **kundërt** multi-source nga të gjitha qelizat bosh të synuara të llojit *t* → distanca e përafërt e çdo kubi. Për kandidatët më të mirë: BFS **i saktë** përpara dhe zgjedhja e synimit me pikë më të mira: `distanca − 2·(fqinjë të zënë)` (mbush "xhepat" para se të mbyllen). | përherë provohet i pari |
| Kontroll anti-mbyllje | Pas mbushjes, flood-fill i hapësirës bosh nga fqinjët: nëse u krijua **zgavër e mbyllur** me qeliza të synuara brenda → refuzo. | në çdo mbushje |
| 2. **Dëbim** | Kubi i llojit të gabuar që zë një qelizë të synuar del në një qelizë "parkimi" (jo-synim). | kur s'ka mbushje |
| 3. **Stafetë** | Një kub i saktë kalon në një synim tjetër të lirë të të njëjtit lloj, për të hapur rrugë. Pranohet vetëm nëse **shikimi përpara** (5 mbushje greedy) jep fitim neto. | kur ngec |
| 4. **Perturbim** | Një kub i gabuar zhvendoset në një vend tjetër parkimi – po ashtu vetëm me fitim neto. | kur ngec |

Në fund, kromozomi **shkurtohet te prefiksi me fitness-in më të mirë** (komandat që s'sjellin kuba të saktë vetëm dëmtojnë).

Pse funksionon:
- **BFS e kundërt** (nga synimet drejt kubave) jep distancat për të gjithë kubat me një kalim të vetëm, në vend të N kalimeve.
- Hapat 3–4 kanë garanci progresi (pranohen vetëm nëse rritet C), prandaj algoritmi nuk bie në cikle.
- Simulatori i brendshëm është kopje 1:1 e rregullave të ESA-s (i shpejtuar me numba) – fitness-i i brendshëm
  përputhet saktësisht me `udp.fitness(x)` zyrtar.

Kompleksiteti: një BFS kushton O(S·6·24), ku S = qelizat bosh rreth sipërfaqes. Për Enterprise një iteracion
zgjat rreth 0.1–0.3 s.

## 3. Rezultatet (të verifikuara me vlerësuesin zyrtar)

| Problemi | Kuba të saktë | Komanda | Fitness zyrtar |
|---|---|---|---|
| ISS | **148 / 148** | 525 / 6 000 | **−0.9886** |
| JWST | 634 / 643 | 5 299 / 30 000 | **−0.9568** |
| Enterprise | 1462 / 1472 | 11 511 / 100 000 | **−0.9746** |

Fitness 0 = asnjë lëvizje, −1 = ideali. ISS u zgjidh plotësisht.

Historiku (fitness): v1 ISS −0.973 / JWST −0.887 / Enterprise −0.892 → v2 −0.989 / −0.905 / −0.911 →
v3 (polish) −0.989 / −0.913 / −0.941 → v4 (kontrolli i hyrjes) −0.989 / −0.926 / −0.941 →
gërmim −0.989 / −0.945 / −0.950 → rindërtim −0.989 / −0.950 / −0.960 → **krater −0.989 / −0.954 / −0.973 → **heqje e lëvizjeve të tepërta −0.989 / −0.957 / −0.975**.

### Raundi i fundit: pranim sipas kubave + pastrim
Krateri dhe rindërtimi pranoheshin vetëm nëse fitness-i përmirësohej menjëherë, kështu që shumë raste
"+1 kub, por shumë komanda" refuzoheshin. Me `NCMODE=1` ato pranohen sa herë që rritet numri i kubave,
dhe pastaj komandat e tepërta hiqen me `prune.py` dhe `shorten.py`. JWST: 632 → 634 kuba (duke u nisur
nga një zgjidhje me 633 kuba e ndërtuar me renditje strikte për zonën problematike, `chain4.sh`).

### Pastrimi i komandave (`prune.py`, `shorten.py`)
Riparimet (gërmimi, rindërtimi, krateri) shpesh e nxjerrin një kub në parkim dhe pastaj e kthejnë në të
njëjtin vend. `prune.py` gjen këto "sythe" në trajektoren e çdo kubi dhe i heq; pas çdo heqjeje e riprodhon
gjithë sekuencën dhe kontrollon të dy rregullat e ESA-s (pa përplasje dhe pa e ndarë grupin) dhe që numri i
kubave të saktë nuk bie. `shorten.py` zëvendëson çdo bllok lëvizjesh radhazi të të njëjtit kub me rrugën më
të shkurtër (BFS). Rezultati: JWST 5 072 → 4 479 komanda, Enterprise 12 965 → 11 513, pa humbur asnjë kub.
Kujdes: në versionin e parë të `prune.py` mungonte kontrolli i ndarjes së grupit dhe fitness-i zyrtar dilte
më i ulët; tani kontrollohet, dhe rezultatet janë verifikuar me `verify.py`.

### Krateri (`crater.py`)
Rindërtimi lokal hiqte së pari kubat më **larg** xhepit, pra e qëronte sipërfaqen e bllokut dhe shpesh
s'arrinte kurrë te xhepi. Krateri bën të kundërtën: gërmon **drejt** objektivit, duke hequr së pari kubin
e lëvizshëm më afër tij, dhe pas çdo heqjeje kontrollon:
- nëse objektivi është xhep: a ka tani rrugë për një kub të tipit të duhur? Po → e fut dhe ndalon gërmimin;
- nëse objektivi është një kub i ngulur me tip të gabuar: a mund të nxirret tani? Po → e nxjerr, dhe
  qeliza e tij bëhet xhep që mbushet me tipin e duhur.
Pastaj krateri rimbushet me kontrollin e hyrjes. Pranohet vetëm nëse fitness-i përmirësohet.
Enterprise: 1447 → 1462, JWST: 630 → 632.

### Hapi i fundit: rindërtimi lokal (`rebuild.py`)
Për xhepat që as gërmimi s'i hap (thellë brenda strukturës), çmontohet një bllok i tërë rreth xhepit:
kubat brenda rrezes r hiqen një nga një, nga jashtë drejt brenda (vetëm ata që s'e ndajnë grupin), dhe
çohen në parkim jashtë bllokut. Pastaj blloku rindërtohet me mbushje greedy me **kontrollin e hyrjes** të
ndezur, që xhepat të mbushen para fqinjëve. Provohen blloqe gjithnjë më të mëdha: nga rreze 2 me 8 kuba
deri në rreze 8 me 160 kuba. Pranohet vetëm nëse numri i kubave të saktë rritet.
JWST: 623 → 630, Enterprise: 1426 → 1447. Kushton më shumë komanda, por çdo kub i saktë vlen shumë më tepër
se komandat shtesë (te Enterprise 1 kub ≈ 600 komanda në fitness).

### Versioni final: gërmimi (`excavate.py`)
Qelizat bosh që mbeten në fund janë "xhepa" me 4–5 fqinjë të zënë: asnjë kub nuk hyn dot me rrotullim.
Riparimi i zakonshëm lëviz vetëm një kub në një kohë, prandaj nuk i hap dot. Gërmimi, për çdo xhep:
1. heq përkohësisht 1–3 kuba rreth xhepit (fqinjë të drejtpërdrejtë, diagonalë ose në rreze 2) dhe i çon
   në qeliza parkimi të paktën 3 qeliza larg,
2. fut në xhep një kub të llojit të duhur (një kub të gabuar, ose edhe një të saktë nga diku tjetër,
   vendi i të cilit është zakonisht më i arritshëm),
3. lë mbushjen greedy t'i rimbushë qelizat e liruara.
Pranohet vetëm nëse numri i kubave të saktë rritet. JWST: 613 → 623, Enterprise: 1416 → 1426.
Opsionet: `deep` (deri në 3 kuba, rreze 2), `deeper` (edhe treshe të përziera), një seed si argument i katërt
për renditje të rastësishme, dhe `tunnel` (eksperimental: hap kalim të drejtë nga sipërfaqja deri te xhepi).

Kufiri i mbetur: te JWST 14 xhepat e fundit janë thellë brenda strukturës (5–6 fqinjë të zënë). Edhe me tunel,
ose kubi i parë i tunelit nuk lëviz dot, ose kubi s'mund të futet në xhep me rrotullim. Për to duhet një
planifikim më i thellë (p.sh. rindërtim i gjithë zonës përreth).

### Përmirësimi në versionin e katërt: kontrolli i "hyrjes" (`entry_check`)
Diagnoza: në fund, asnjë nga qelizat bosh të synuara nuk arrihej nga ndonjë kub i lirë. Arsyeja është gjeometrike:
që një kub të hyjë në një qelizë me rrotullim, rregullat kërkojnë që disa qeliza fqinje të jenë bosh.
Një qelizë me 5 fqinjë të zënë (shpesh edhe me 4) nuk mbushet dot kurrë.

Rregulli i ri: pas çdo mbushjeje kontrollohen qelizat bosh të synuara në rreze 2. Nëse ndonjëra ishte e
"hyrshme" (ekzistonte të paktën një lëvizje e ligjshme që hyn në të) dhe tani nuk është më, mbushja refuzohet.
Kjo e detyron vetvetiu renditjen e duhur: xhepi mbushet para fqinjëve. JWST u rrit nga 602 (pa riparim) në 613.

Në versionin final kontrolli bëhet **para** lëvizjes (kubi vendoset virtualisht në destinacion), pa
lëvizur dhe rikthyer gjendjen; kjo e bëri rreth 8 herë më të shpejtë. Me `entry_rad=1` kontrollohen vetëm
6 fqinjët (më shpejt, por pak më keq te JWST: 609 kundrejt 613). Te Enterprise, edhe kështu, një ekzekutim
nga zero arrin vetëm 1261 kuba në 25 minuta, ndaj aty mbetet zgjidhja e v3 (1416).
Një eksperiment tjetër, "rinisja me përparësi" (qelizat që mbetën bosh ndërtohen të parat në ekzekutimin
e radhës), nuk dha përmirësim dhe nuk përdoret.

### Përmirësimi në versionin e tretë: `polish.py` (riparim nga zgjidhja më e mirë)
Në vend që algoritmi të niset nga zero, `polish.py` e riprodhon zgjidhjen më të mirë të ruajtur dhe
vazhdon **vetëm me fazën e riparimit**, me kërkim shumë më të gjerë: deri në 120 kuba kandidatë,
rrugë deri në 20 lëvizje, 25 destinacione për kub dhe shikim përpara deri në 10 mbushje.
Çdo lëvizje pranohet vetëm nëse rrit numrin e kubave të saktë, kështu që rezultati s'mund të përkeqësohet.
Meqë zgjedhja e kandidatëve është e rastësishme, përsëritja me seed-e të ndryshme jep fitime të reja.
Enterprise u rrit nga 1381 në 1416 kuba të saktë, JWST nga 602 në 606.

### Përmirësimet në versionin e dytë
1. **Renditja e ndërtimit me zbërthim virtual.** Forma e synuar zbërthehet virtualisht: hiqen një nga një
   kubat që mund të dalin jashtë kutisë kufizuese. Renditja e kundërt e heqjes = renditje ndërtimi
   "nga brenda jashtë". Gjatë mbushjes lejohen vetëm qelizat bosh brenda një "dritareje" (10–60) nga ato
   që duhen ndërtuar më herët, që qelizat e brendshme të mbushen para se t'i mbyllin shtresat e jashtme.
2. **Perturbim më i fortë.** Kur algoritmi ngec, lejohen të lëvizin përkohësisht edhe kuba të saktë afër
   problemit (distancë ≤ 2), vetëm nëse 8 hapa përpara japin fitim neto.
3. **Kontroll global i arritshmërisë** (opsioni `global`): refuzohet çdo mbushje që i bën të paarritshme
   qelizat bosh të synuara për një kub që vjen nga jashtë. Ndihmon te JWST.
4. **Multi-start.** Rastësi e vogël në renditjen e kandidatëve (`noise`) + parametra të rastësishëm;
   ekzekutohet shumë herë dhe ruhet më i miri (`multi.py`).

## 4. Si ta ekzekutosh

```bash
git clone https://github.com/esa/SpOC3.git
pip install numpy numba matplotlib
export SPOC3_DIR="SpOC3/Challenge 3 Programmable Cubes"
# multi-start: problemi, nr_ekzekutimesh, limiti_kohes_per_ekzekutim_s, seed_fillestar [global]
RANK=1 python3 multi.py ISS 30 60 0
RANK=1 ENTRY=1 python3 multi.py JWST 20 600 300
RANK=1 python3 multi.py Enterprise 6 1200 300
# riparim nga zgjidhja me e mire: problemi, koha_s, seed [global]
python3 polish.py Enterprise 600 11
python3 polish.py JWST 300 12 global
# gërmim i xhepave të mbyllur (deep = kërkim më i gjerë)
python3 excavate.py JWST 600 deep
python3 excavate.py Enterprise 800 deep
# rindërtim lokal i blloqeve rreth xhepave (seed si argument i tretë)
python3 rebuild.py JWST 500 31
python3 rebuild.py Enterprise 600 21
# krater drejt xhepave/kubave të ngulur: koha, seed, maksimumi i kubave të hequr
python3 crater.py JWST 400 1 80
python3 crater.py Enterprise 800 3 80
# pastrimi i komandave (pa humbur kuba)
python3 prune.py Enterprise 1500
python3 shorten.py Enterprise
# raundi i fundit: pranim sipas kubave, pastaj pastrim
NCMODE=1 python3 crater.py JWST 300 1 120
python3 prune.py JWST 400 && python3 shorten.py JWST pruned_JWST_x.npy
python3 verify.py JWST "$SPOC3_DIR"   # fitness zyrtar
python3 verify.py ISS              # fitness zyrtar me kodin e ESA
python3 make_submission.py         # krijon submission_iss.json etj. për https://optimize.esa.int/submit
```

Skedarët `*_x.npy` janë zgjidhjet më të mira deri tani; `*.score` mban fitness-in e tyre, që `multi.py` ta zëvendësojë vetëm kur gjen diçka më të mirë. `make_submission.py` vetëm krijon JSON-at lokalisht, nuk dorëzon asgjë.

## 5. Ide për përmirësim

- Më shumë përsëritje të `polish.py` me seed-e të reja (sidomos Enterprise, ende përmirësohet).
- Ta bësh kontrollin e hyrjes më të shpejtë (p.sh. vetëm për 6 fqinjët e drejtpërdrejtë, ose me memorie të
  rezultateve), që të përdoret edhe te Enterprise – aty pritet fitimi më i madh.
- Më shumë ekzekutime me `ENTRY=1` për JWST.
- Rindërtim i blloqeve rreth disa xhepave njëherësh, ose me renditjen e ndërtimit (`compute_build_rank`) brenda bllokut.
- **Lëvizje paralele në rrugë**: shkurto rrugët duke lejuar kuba të tjerë si "ura" të përkohshme.
- **Faza e fundit me kërkim lokal** (p.sh. simulated annealing mbi renditjen e kubave) për kubat e fundit të ngecur.
