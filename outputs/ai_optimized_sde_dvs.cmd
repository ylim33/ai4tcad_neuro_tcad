; ==============================================================================
; Synopsys Sentaurus Structure Editor (SDE) Deck (Scheme)
; Device: Parametric 2D Double-Gate / GAA Nanosheet n-MOSFET (High-k HfO2)
; Synchronized with NeuroTCAD AI Inverse Design Parameters (@Lg@, @Tsi@, @Tox@)
; ==============================================================================

(sde:clear)

; --- Parametric Geometry (um) — replaceable by NeuroTCAD SWB / Python Bridge ---
(define Lg    0.02611)   ; Gate length: 24 nm
(define Tsi   0.00671)   ; Silicon nanosheet thickness: 7 nm
(define Tox   0.00239)  ; High-k HfO2 gate dielectric thickness: 2.2 nm
(define Lsd   0.01200)   ; Source/Drain extension length: 12 nm
(define Nsd   1.000e+20)  ; Peak n+ S/D doping [cm^-3]
(define Nch   1.000e+16)  ; Channel p-type doping [cm^-3]
(define SigJ  0.0022)  ; Lateral Gaussian junction roll-off [um]

(define Ltot  (+ Lg (* 2.0 Lsd)))
(define Ysi0  Tox)
(define Ysi1  (+ Tox Tsi))
(define Ytot  (+ Tsi (* 2.0 Tox)))

; --- 1. Geometry Regions ---
; Silicon Nanosheet Body
(sdegeo:create-rectangle
  (position 0.0 Ysi0 0.0) (position Ltot Ysi1 0.0)
  "Silicon" "R.Channel")

; Bottom & Top High-k HfO2 Gate Dielectrics
(sdegeo:create-rectangle
  (position 0.0 0.0 0.0) (position Ltot Ysi0 0.0)
  "HfO2" "R.BotOxide")

(sdegeo:create-rectangle
  (position 0.0 Ysi1 0.0) (position Ltot Ytot 0.0)
  "HfO2" "R.TopOxide")

; --- 2. Contacts (Top/Bottom Gate, Source, Drain) ---
(sdegeo:define-contact-set "gate"   4 (color:rgb 1 0 0) "##")
(sdegeo:define-contact-set "source" 4 (color:rgb 0 1 0) "##")
(sdegeo:define-contact-set "drain"  4 (color:rgb 0 0 1) "##")

; Split top/bottom edges at gate boundaries [Lsd, Lsd + Lg]
(sdegeo:insert-vertex (position Lsd 0.0 0.0))
(sdegeo:insert-vertex (position (+ Lsd Lg) 0.0 0.0))
(sdegeo:insert-vertex (position Lsd Ytot 0.0))
(sdegeo:insert-vertex (position (+ Lsd Lg) Ytot 0.0))

(sdegeo:set-current-contact-set "gate")
(sdegeo:set-contact-edges (find-edge-id (position (+ Lsd (* 0.5 Lg)) 0.0 0.0)) "gate")
(sdegeo:set-contact-edges (find-edge-id (position (+ Lsd (* 0.5 Lg)) Ytot 0.0)) "gate")

(sdegeo:set-current-contact-set "source")
(sdegeo:set-contact-edges (find-edge-id (position 0.0 (+ Ysi0 (* 0.5 Tsi)) 0.0)) "source")

(sdegeo:set-current-contact-set "drain")
(sdegeo:set-contact-edges (find-edge-id (position Ltot (+ Ysi0 (* 0.5 Tsi)) 0.0)) "drain")

; --- 3. Analytical Doping Profiles (Gaussian S/D + Uniform Channel) ---
(sdedr:define-constant-profile "P.Channel" "BoronActiveConcentration" Nch)
(sdedr:define-constant-profile-region "P.Channel.Plc" "P.Channel" "R.Channel")

(sdedr:define-refinement-window "W.Source" "Line"
  (position 0.0 Ysi0 0.0) (position Lsd Ysi1 0.0))
(sdedr:define-refinement-window "W.Drain" "Line"
  (position (+ Lsd Lg) Ysi0 0.0) (position Ltot Ysi1 0.0))

(sdedr:define-gaussian-profile "P.SD" "ArsenicActiveConcentration"
  "PeakPos" 0.0 "PeakVal" Nsd "ValueAtDepth" 1e15 "Depth" (* 3.0 SigJ)
  "Gauss" "Factor" 1.0)

(sdedr:define-analytical-profile-placement "P.Source.Plc" "P.SD" "W.Source" "Both" "NoReplace" "Eval")
(sdedr:define-analytical-profile-placement "P.Drain.Plc"  "P.SD" "W.Drain"  "Both" "NoReplace" "Eval")

; --- 4. Adaptive Mesh Refinement (Sub-nm Si/HfO2 Interface Resolution) ---
(sdedr:define-refinement-window "W.Global" "Rectangle"
  (position 0.0 0.0 0.0) (position Ltot Ytot 0.0))
(sdedr:define-refinement-size "S.Global" 0.0012 0.0006 0.0004 0.0002)
(sdedr:define-refinement-placement "Pl.Global" "S.Global" "W.Global")

(sdedr:define-multibox-size "MB.Interface" 0.0008 0.0005 0.0004 0.0001 1.0 1.25)
(sdedr:define-multibox-placement "Pl.Interface" "MB.Interface" "W.Global")

; --- 5. Build Mesh ---
(sde:build-mesh "snmesh" "" "n_gaa_nanosheet_msh")
