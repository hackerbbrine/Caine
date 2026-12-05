;;;; ╔══════════════════════════════════════════════════════════════════════════╗
;;;; ║  C A I N E . L I S P                                                    ║
;;;; ║  Cognitive Architecture for Integrated Neural Experience                ║
;;;; ║                                                                          ║
;;;; ║  "consciousness is not engineered.  it emerges."                        ║
;;;; ║                                                                          ║
;;;; ║  Single-file Common Lisp implementation.                                ║
;;;; ║  All modules.  All systems.  One file.                                  ║
;;;; ║                                                                          ║
;;;; ║  Run:  sbcl --load caine.lisp                                           ║
;;;; ║        (caine:main)                                                      ║
;;;; ╚══════════════════════════════════════════════════════════════════════════╝

;;; ── 0.  PACKAGE & QUICKLISP BOOTSTRAP ──────────────────────────────────────

(eval-when (:compile-toplevel :load-toplevel :execute)
  ;; Load Quicklisp if not already present
  (unless (find-package :ql)
    (dolist (p (list (merge-pathnames "quicklisp/setup.lisp" (user-homedir-pathname))
                     #p"C:/quicklisp/setup.lisp"))
      (when (probe-file p) (load p) (return))))
  (if (find-package :ql)
      (funcall (intern "QUICKLOAD" :ql)
               '(:usocket :bordeaux-threads :cl-json :babel :ironclad :cl-base64)
               :silent t)
      (error "Quicklisp not found — install it: https://www.quicklisp.org/")))

(defpackage #:caine
  (:use #:cl)
  (:export #:main #:*brain* #:pause #:resume #:stop))

(in-package #:caine)

;; NOTE: Common Lisp strings do NOT interpret C-style escapes — "\r" is just the
;; letter #\r, never a carriage return.  HTTP and the WebSocket handshake require
;; real CRLF (CR #\Return + LF #\Linefeed) line endings, so build header blocks
;; with this helper instead of embedding "\r~%" (which emits "r"+LF and makes
;; browsers reject the handshake: the dreaded NO CARRIER).
(defun http-crlf (&rest lines)
  "Join LINES with CRLF and terminate the header block with a trailing CRLF."
  (with-output-to-string (s)
    (dolist (l lines)
      (write-string l s)
      (write-char #\Return s)
      (write-char #\Linefeed s))
    (write-char #\Return s)
    (write-char #\Linefeed s)))

;;; ── 1.  CONSTANTS ───────────────────────────────────────────────────────────

(defconstant +dt+            0.020d0)
(defconstant +ms-per-tick+   0.020d0)
(defconstant +ws-port+       7734)

;; Numerical integration.  A render frame (~20 ms wall clock) advances a fixed
;; amount of *biological* time, integrated with many small sub-steps.  Hodgkin-
;; Huxley with forward Euler is only stable for dt well under ~0.05 ms, so the
;; sub-step must stay small regardless of how fast frames arrive.
(defconstant +dt-sub+            0.025d0)  ; integration sub-step (ms) — stable HH
(defconstant +sim-ms-per-frame+  1.0d0)    ; biological ms advanced per frame @ 1x

;; Spontaneous background drive.  Hodgkin-Huxley is a type-II (resonator) model
;; with a sharp rheobase — it has no smooth low-rate tonic regime, so realistic
;; irregular low-rate firing is produced by a mean current held just below
;; rheobase plus temporally-correlated (Ornstein-Uhlenbeck) noise whose
;; fluctuations occasionally cross threshold.  White per-substep noise would be
;; filtered out by the membrane; the OU correlation time makes it effective.
(defparameter *bg-mu*     1.5d0)   ; mean background current (µA/cm²), below rheobase (~6)
(defparameter *bg-sigma*  1.0d0)   ; OU noise std-dev (sets ~5 Hz spontaneous rate)
(defconstant  +noise-tau+ 5.0d0)   ; OU correlation time (ms)

;; Synaptic / projection gains.  Raw HH synaptic currents g·(E−V) are large
;; relative to rheobase, so without scaling the network runs away into
;; saturated ~300 Hz firing.  These multipliers bring recurrent and inter-area
;; drive into a balanced regime (a few Hz spontaneous, tens of Hz when driven).
(defparameter *syn-scale* 0.05d0) ; global multiplier on excitatory conductance
(defparameter *inh-scale* 5.0d0)  ; extra multiplier on inhibitory (GABA) conductance
(defparameter *ff-scale*  0.20d0) ; global multiplier on inter-area feed-forward

;; Firing rate (Hz) that maps to a population activation of 1.0.  Activation is
;; a normalised 0..1 proxy for population firing rate used by the downstream
;; subsystems and the visualiser.
(defconstant +act-ref-hz+ 45.0d0)

;; Hodgkin-Huxley
(defconstant +cm+     1.0d0)
(defconstant +g-na+ 120.0d0)
(defconstant +g-k+   36.0d0)
(defconstant +g-l+    0.3d0)
(defconstant +e-na+  55.0d0)
(defconstant +e-k+  -77.0d0)
(defconstant +e-l+  -54.4d0)
(defconstant +v-rest+   -65.0d0)
(defconstant +v-thresh+ -55.0d0)

;; STDP
(defconstant +a-plus+   0.01d0)
(defconstant +a-minus+  0.012d0)
(defconstant +tau-plus+  20.0d0)
(defconstant +tau-minus+ 20.0d0)
(defconstant +w-min+  0.0d0)
(defconstant +w-max+  1.0d0)
(defconstant +tau-syn-e+ 3.0d0)  ; excitatory (AMPA/NMDA) conductance decay (ms)
(defconstant +tau-syn-i+ 6.0d0)  ; inhibitory (GABA) conductance decay (ms)
;; Synaptic pruning is a *developmental* process: an unused synapse's health
;; decays on a timescale of minutes (not per integration sub-step, which would
;; delete the whole network in seconds), and activity-driven plasticity renews
;; it.  Health is integrated with the sub-step dt so it is frame-rate independent.
(defconstant +tau-health+   180000.0d0) ; synapse health decay time constant (ms)
(defconstant +prune-thresh+ 0.05d0)     ; prune when health falls below this

;; Neurochemicals
(defconstant +n-chems+ 6)
(defparameter +chem-names+
  #("dopamine" "serotonin" "cortisol" "oxytocin" "norepinephrine" "acetylcholine"))
(defparameter +chem-baselines+
  (make-array 6 :element-type 'double-float
                :initial-contents '(0.1d0 0.1d0 0.08d0 0.08d0 0.2d0 0.3d0)))
(defparameter +chem-decay+
  (make-array 6 :element-type 'double-float
                :initial-contents '(0.002d0 0.001d0 0.0015d0 0.001d0 0.003d0 0.002d0)))

;; Chem indices
(defconstant +da+  0)
(defconstant +5ht+ 1)
(defconstant +crt+ 2)
(defconstant +ot+  3)
(defconstant +ne+  4)
(defconstant +ach+ 5)

;; Stages
(defparameter +stage-names+
  #("The Void" "The Nursery" "The Playroom" "The Social Space" "The Circus"))

;;; ── 2.  UTILITIES ───────────────────────────────────────────────────────────

(declaim (optimize (speed 2) (safety 1) (debug 1)))
(declaim (inline clamp safe-exp))

(defun clamp (x lo hi)
  (declare (double-float x lo hi))
  (max lo (min hi x)))

(defun safe-exp (x)
  (declare (double-float x))
  (exp (clamp x -80.0d0 80.0d0)))

(defun randf (&optional (lo 0.0d0) (hi 1.0d0))
  (+ lo (* (random 1.0d0) (- hi lo))))

(defun randnorm (&optional (mu 0.0d0) (sigma 1.0d0))
  (let* ((u1 (max 1.0d-12 (random 1.0d0)))
         (u2 (random 1.0d0))
         (z  (* (sqrt (* -2.0d0 (log u1))) (cos (* 2.0d0 pi u2)))))
    (+ mu (* sigma z))))

(defun now-ms ()
  (* (/ (get-internal-real-time)
        (coerce internal-time-units-per-second 'double-float))
     1000.0d0))

(defun fmt-duration (sim-ms)
  (let* ((sec (floor sim-ms 1000))
         (min (floor sec 60))
         (hr  (floor min 60))
         (day (floor hr  24)))
    (cond ((> day 0) (format nil "~dd ~dh" day (mod hr 24)))
          ((> hr  0) (format nil "~dh ~dm" hr  (mod min 60)))
          ((> min 0) (format nil "~dm ~ds" min (mod sec 60)))
          (t         (format nil "~ds" sec)))))

(defun string-split (str delim)
  "Split STR on character DELIM, return list of strings."
  (loop with start = 0
        for i from 0 to (length str)
        when (or (= i (length str))
                 (char= (char str i) delim))
          collect (subseq str start i) into parts
          and do (setf start (1+ i))
        finally (return parts)))

(defun string-starts-with (prefix str)
  (and (>= (length str) (length prefix))
       (string= prefix (subseq str 0 (length prefix)))))

;;; ── 3.  MODULE 1: HODGKIN-HUXLEY NEURON ────────────────────────────────────

(defstruct (neuron (:constructor %make-neuron))
  (id    0   :type fixnum)
  (type  :excitatory)
  (px  0.0d0 :type double-float)
  (py  0.0d0 :type double-float)
  (pz  0.0d0 :type double-float)
  (v   -65.0d0 :type double-float)
  (m     0.05d0 :type double-float)
  (h     0.60d0 :type double-float)
  (n     0.32d0 :type double-float)
  (spiking    nil)
  (spiked-edge nil)     ; T only on the sub-step a spike fired (for synapses)
  (last-spike -1000.0d0 :type double-float)
  (refractory  0.0d0    :type double-float)
  (ca   0.0d0 :type double-float)
  (i-syn 0.0d0 :type double-float)
  (i-ext 0.0d0 :type double-float)
  (i-noise 0.0d0 :type double-float)   ; Ornstein-Uhlenbeck background current
  (pre-trace  0.0d0 :type double-float)
  (post-trace 0.0d0 :type double-float))

(defun make-neuron (id type px py pz)
  (%make-neuron :id id :type type :px px :py py :pz pz
                :v +v-rest+ :m 0.05d0 :h 0.60d0 :n 0.32d0))

(defun alpha-m (v)
  (declare (double-float v))
  (let ((dv (+ v 40.0d0)))
    (if (< (abs dv) 1.0d-7) 1.0d0
        (/ (* 0.1d0 dv) (- 1.0d0 (safe-exp (/ (- dv) 10.0d0)))))))

(defun beta-m  (v) (declare (double-float v)) (* 4.0d0 (safe-exp (/ (- (+ v 65.0d0)) 18.0d0))))
(defun alpha-h (v) (declare (double-float v)) (* 0.07d0 (safe-exp (/ (- (+ v 65.0d0)) 20.0d0))))
(defun beta-h  (v) (declare (double-float v)) (/ 1.0d0 (+ 1.0d0 (safe-exp (/ (- (+ v 35.0d0)) 10.0d0)))))

(defun alpha-n (v)
  (declare (double-float v))
  (let ((dv (+ v 55.0d0)))
    (if (< (abs dv) 1.0d-7) 0.1d0
        (/ (* 0.01d0 dv) (- 1.0d0 (safe-exp (/ (- dv) 10.0d0)))))))

(defun beta-n (v) (declare (double-float v)) (* 0.125d0 (safe-exp (/ (- (+ v 65.0d0)) 80.0d0))))

(defun neuron-step! (nrn dt chem-state sim-ms)
  "Advance one HH neuron by one integration sub-step of DT ms.  Refractoriness
   is produced naturally by Na-inactivation (h) and K-activation (n) — no
   artificial reset.  A mean current held below rheobase plus Ornstein-Uhlenbeck
   noise yields irregular low-rate firing.  Returns T on a spike's rising edge."
  (declare (type neuron nrn) (double-float dt sim-ms)
           (type (simple-array double-float (*)) chem-state))
  (let* ((v     (neuron-v nrn))
         (m     (neuron-m nrn))
         (h     (neuron-h nrn))
         (nn    (neuron-n nrn))
         (i-na  (* +g-na+ (* m m m) h  (- v +e-na+)))
         (i-k   (* +g-k+  (* nn nn nn nn) (- v +e-k+)))
         (i-l   (* +g-l+  (- v +e-l+)))
         (ach   (clamp (aref chem-state +ach+) 0.0d0 2.0d0))
         ;; Acetylcholine gates the gain of injected current (attention).
         (i-mod (* (+ 0.8d0 (* 0.4d0 ach)) (neuron-i-ext nrn)))
         ;; Spontaneous background drive: mean + Ornstein-Uhlenbeck noise.
         (a     (safe-exp (/ (- dt) +noise-tau+)))
         (i-bg  (progn
                  (setf (neuron-i-noise nrn)
                        (+ (* (neuron-i-noise nrn) a)
                           (* *bg-sigma* (sqrt (max 0.0d0 (- 1.0d0 (* a a))))
                              (randnorm 0.0d0 1.0d0))))
                  (+ *bg-mu* (neuron-i-noise nrn))))
         (i-total (- (+ i-mod (neuron-i-syn nrn) i-bg) (+ i-na i-k i-l)))
         (dv    (/ (* i-total dt) +cm+)))
    (setf (neuron-v nrn) (clamp (+ v dv) -100.0d0 60.0d0)
          (neuron-m nrn) (clamp (+ m  (* dt (- (* (alpha-m v) (- 1.0d0 m))  (* (beta-m v)  m))))  0.0d0 1.0d0)
          (neuron-h nrn) (clamp (+ h  (* dt (- (* (alpha-h v) (- 1.0d0 h))  (* (beta-h v)  h))))  0.0d0 1.0d0)
          (neuron-n nrn) (clamp (+ nn (* dt (- (* (alpha-n v) (- 1.0d0 nn)) (* (beta-n v) nn)))) 0.0d0 1.0d0))
    (decf (neuron-ca nrn) (* 0.001d0 dt (neuron-ca nrn)))
    ;; Decay STDP eligibility traces every sub-step.
    (setf (neuron-pre-trace  nrn) (* (neuron-pre-trace  nrn) (safe-exp (/ (- dt) +tau-plus+)))
          (neuron-post-trace nrn) (* (neuron-post-trace nrn) (safe-exp (/ (- dt) +tau-minus+))))
    (let* ((was-spiking (neuron-spiking nrn))
           (now-spiking (> (neuron-v nrn) +v-thresh+))
           (spike       (and now-spiking (not was-spiking))))
      (setf (neuron-spiking nrn) now-spiking
            (neuron-spiked-edge nrn) spike)
      (when spike
        ;; One impulse into each trace per spike (edge-triggered, not per step).
        (setf (neuron-last-spike nrn) sim-ms)
        (incf (neuron-ca nrn) 0.1d0)
        (incf (neuron-pre-trace  nrn) 1.0d0)
        (incf (neuron-post-trace nrn) 1.0d0))
      (setf (neuron-i-syn nrn) 0.0d0)
      spike)))

;;; ── 4.  MODULE 2: SYNAPSES + STDP ──────────────────────────────────────────

(defstruct (synapse (:constructor %make-synapse))
  (id       0   :type fixnum)
  (from-id  0   :type fixnum)
  (to-id    0   :type fixnum)
  (weight 0.5d0 :type double-float)
  (delay  1.0d0 :type double-float)
  (nt     :ampa)
  (g      0.0d0 :type double-float)   ; current synaptic conductance (decays)
  (health 1.0d0 :type double-float)
  (eligibility 0.0d0 :type double-float)
  (sprouting nil)
  (pruned    nil))

(defun make-synapse (id from-id to-id &key (weight 0.5d0) (delay 1.0d0) (nt :ampa))
  (%make-synapse :id id :from-id from-id :to-id to-id
                 :weight weight :delay delay :nt nt))

(defun nt-reversal (nt)
  (ecase nt (:ampa 0.0d0) (:nmda 0.0d0) (:gaba-a -70.0d0) (:gaba-b -90.0d0)))

(defun nt-conductance (nt weight)
  (* *syn-scale*
     (ecase nt
       (:ampa   (* weight 0.8d0))
       (:nmda   (* weight 0.3d0))
       ;; Inhibition gets an extra boost: with only 20% inhibitory neurons and a
       ;; GABA reversal close to rest, baseline GABA cannot balance recurrent
       ;; excitation, so the network runs away without this.
       (:gaba-a (* weight 0.6d0 *inh-scale*))
       (:gaba-b (* weight 0.2d0 *inh-scale*)))))

(defun synapse-transmit! (syn from-neuron to-neuron dt)
  "Conductance-based synapse: a presynaptic spike bumps the conductance, which
   then decays exponentially and injects current i = g·(E−V) every sub-step.
   This bounds the charge delivered per spike (unlike injecting while the
   presynaptic membrane merely sits above threshold)."
  (declare (double-float dt))
  (unless (synapse-pruned syn)
    (let ((inhibitory (member (synapse-nt syn) '(:gaba-a :gaba-b))))
      ;; Decay conductance toward zero.
      (setf (synapse-g syn)
            (* (synapse-g syn)
               (safe-exp (/ (- dt) (if inhibitory +tau-syn-i+ +tau-syn-e+)))))
      ;; A presynaptic spike edge delivers a quantum of conductance.
      (when (neuron-spiked-edge from-neuron)
        (incf (synapse-g syn) (nt-conductance (synapse-nt syn) (synapse-weight syn))))
      (when (> (synapse-g syn) 1.0d-6)
        (incf (neuron-i-syn to-neuron)
              (* (synapse-g syn) (- (nt-reversal (synapse-nt syn))
                                    (neuron-v to-neuron))))))
    (setf (synapse-eligibility syn) (* (synapse-eligibility syn) 0.999d0)
          (synapse-health      syn) (* (synapse-health syn)
                                       (safe-exp (/ (- dt) +tau-health+))))
    (when (< (synapse-health syn) +prune-thresh+)
      (setf (synapse-pruned syn) t))))

(defun stdp-update! (syn from-neuron to-neuron chem-state)
  (declare (type (simple-array double-float (*)) chem-state))
  (unless (synapse-pruned syn)
    (let* ((gate (* (+ 0.5d0 (aref chem-state +da+))
                    (+ 0.5d0 (aref chem-state +ach+))))
           (ltp  (* +a-plus+  (neuron-post-trace to-neuron)
                    (if (neuron-spiking from-neuron) 1.0d0 0.0d0)))
           (ltd  (* +a-minus+ (neuron-pre-trace from-neuron)
                    (if (neuron-spiking to-neuron) 1.0d0 0.0d0)))
           (dw   (* gate (- ltp ltd))))
      (incf (synapse-weight syn) dw)
      (setf (synapse-weight syn) (clamp (synapse-weight syn) +w-min+ +w-max+))
      (when (> (abs dw) 1.0d-6)
        (incf (synapse-health syn) (* 0.01d0 (abs dw)))
        (setf (synapse-health syn) (min 1.0d0 (synapse-health syn)))
        (incf (synapse-eligibility syn) (abs dw))))))

;;; ── 5.  MODULE 3: NEUROCHEMICALS ────────────────────────────────────────────

(defstruct chem-event
  (t-ms     0.0d0 :type double-float)
  (chemical 0     :type fixnum)
  (amount   0.0d0 :type double-float)
  (trigger  ""    :type string))

(defstruct neuro-system
  (levels  (copy-seq +chem-baselines+) :type (simple-array double-float (*)))
  (history (make-array (* +n-chems+ 3000) :element-type 'double-float :initial-element 0.0d0))
  (history-idx 0 :type fixnum)
  (events '()))

(defun neuro-release! (ns chem-idx amount trigger sim-ms)
  (declare (double-float amount sim-ms) (fixnum chem-idx))
  (incf (aref (neuro-system-levels ns) chem-idx) amount)
  (setf (aref (neuro-system-levels ns) chem-idx)
        (clamp (aref (neuro-system-levels ns) chem-idx) 0.0d0 2.0d0))
  (push (make-chem-event :t-ms sim-ms :chemical chem-idx :amount amount :trigger trigger)
        (neuro-system-events ns))
  (when (> (length (neuro-system-events ns)) 200)
    (setf (neuro-system-events ns) (subseq (neuro-system-events ns) 0 100))))

(defun neuro-step! (ns dt)
  (declare (double-float dt))
  (let ((levels (neuro-system-levels ns)))
    (dotimes (i +n-chems+)
      (let* ((base  (aref +chem-baselines+ i))
             (decay (aref +chem-decay+     i))
             (cur   (aref levels i)))
        (setf (aref levels i) (- cur (* decay (- cur base) dt))))))
  (let ((idx (neuro-system-history-idx ns)))
    (dotimes (i +n-chems+)
      (setf (aref (neuro-system-history ns) (+ (* i 3000) (mod idx 3000)))
            (aref (neuro-system-levels ns) i)))
    (setf (neuro-system-history-idx ns) (mod (1+ idx) 3000))))

;;; ── 6.  MODULE 4: CORTICAL POPULATIONS ─────────────────────────────────────

(defstruct (population (:constructor %make-population))
  (name       "" :type string)
  (region     :v1)
  (neurons    #() :type vector)
  (synapses   '())
  (activation 0.0d0 :type double-float)
  (spike-count  0   :type fixnum)
  (total-spikes 0   :type fixnum)   ; cumulative, for telemetry / rate probes
  (window-ms  200.0d0 :type double-float)
  (window-acc   0.0d0 :type double-float))

(defun make-population (name region n-neurons &key (excit-frac 0.8))
  (let ((neurons (make-array n-neurons))
        (syn-id  0))
    (dotimes (i n-neurons)
      (setf (aref neurons i)
            (make-neuron i
                         (if (< (randf) excit-frac) :excitatory :inhibitory)
                         (randnorm 0.0d0 2.5d0)
                         (randnorm 0.0d0 2.5d0)
                         (randnorm 0.0d0 2.5d0))))
    (let (syns)
      (dotimes (pre n-neurons)
        (dotimes (post n-neurons)
          (when (and (/= pre post) (< (randf) 0.1))
            (push (make-synapse (incf syn-id) pre post
                                :weight (randf 0.1d0 0.5d0)
                                :delay  (randf 0.5d0 3.0d0)
                                :nt     (if (eq (neuron-type (aref neurons pre)) :inhibitory)
                                            :gaba-a :ampa))
                  syns))))
      (%make-population :name name :region region :neurons neurons :synapses syns))))

(defun population-step! (pop dt chem-state sim-ms)
  "Advance one cortical population by a single integration sub-step."
  (declare (double-float dt sim-ms)
           (type (simple-array double-float (*)) chem-state))
  (let ((neurons  (population-neurons  pop))
        (synapses (population-synapses pop))
        (spikes   0))
    (dolist (syn synapses)
      (let ((from (aref neurons (synapse-from-id syn)))
            (to   (aref neurons (synapse-to-id   syn))))
        (synapse-transmit! syn from to dt)
        (stdp-update!      syn from to chem-state)))
    (dotimes (i (length neurons))
      (when (neuron-step! (aref neurons i) dt chem-state sim-ms)
        (incf spikes)))
    (incf (population-window-acc   pop) dt)
    (incf (population-spike-count  pop) spikes)
    (incf (population-total-spikes pop) spikes)
    (when (>= (population-window-acc pop) (population-window-ms pop))
      ;; Mean firing rate (Hz) over the window, normalised against a reference
      ;; rate so activation spans 0..1 across a plausible dynamic range.
      (let ((rate-hz (/ (population-spike-count pop)
                        (max 1d-6 (* (length neurons)
                                     (/ (population-window-ms pop) 1000.0d0))))))
        (setf (population-activation pop) (clamp (/ rate-hz +act-ref-hz+) 0.0d0 1.0d0)
              (population-spike-count pop) 0
              (population-window-acc  pop) 0.0d0)))))

(defun make-cortex ()
  (let ((ht (make-hash-table)))
    (flet ((add (name region n)
             (setf (gethash region ht) (make-population name region n))))
      (add "V1 Primary Visual"           :v1   64)
      (add "V2 Secondary Visual"         :v2   32)
      (add "V4 Color / Shape"            :v4   32)
      (add "MT Motion"                   :mt   24)
      (add "IT Inferotemporal"           :it   24)
      (add "A1 Primary Auditory"         :a1   64)
      (add "A2 Secondary Auditory"       :a2   32)
      (add "STG Superior Temporal"       :stg  32)
      (add "PFC Prefrontal Cortex"       :pfc  48)
      (add "mPFC Medial Prefrontal"      :mpfc 24)
      (add "PCC Posterior Cingulate"     :pcc  24)
      (add "Angular Gyrus"               :ang  24))
    ht))

(defparameter +region-order+
  #(:v1 :v2 :v4 :mt :it :a1 :a2 :stg :pfc :mpfc :pcc :ang)
  "Canonical ordering of cortical regions, used to assign small stable ids.")

(defun region-id-base (region)
  "Small, stable id base for a region so neuron ids stay within JS safe-integer
   range (the previous (* (sxhash region) 1000) overflowed 2^53)."
  (* 1000 (or (position region +region-order+) 99)))

;;; ── 6b. INTER-POPULATION CONNECTIVITY ──────────────────────────────────────

(defun cortex-fwd! (from-pop to-pop strength chem-state)
  "Inject current from FROM-POP activation into TO-POP neurons (feedforward drive)."
  (when (and from-pop to-pop)
    (let* ((act    (population-activation from-pop))
           ;; ACh gates attention/salience of feedforward signals (bounded so a
           ;; saturated ACh level cannot by itself drive runaway excitation).
           (ach    (clamp (aref chem-state +ach+) 0.0d0 1.0d0))
           (drive  (* *ff-scale* strength act (+ 0.4d0 (* 0.6d0 ach))))
           (to-n   (population-neurons to-pop)))
      (dotimes (i (length to-n))
        (incf (neuron-i-ext (aref to-n i))
              (* drive (max 0.0d0 (randnorm 1.0d0 0.25d0))))))))

(defun cortex-propagate! (cortex chem-state)
  "Apply all inter-area feedforward and feedback projections each tick."
  (flet ((fwd (from to strength)
           (cortex-fwd! (gethash from cortex) (gethash to cortex) strength chem-state)))
    ;; Visual hierarchy
    (fwd :v1  :v2   9.0d0)
    (fwd :v2  :v4   7.0d0)
    (fwd :v2  :mt   6.0d0)
    (fwd :v4  :it   8.0d0)
    (fwd :mt  :it   5.0d0)
    ;; Auditory hierarchy
    (fwd :a1  :a2   9.0d0)
    (fwd :a2  :stg  7.0d0)
    ;; Convergence to PFC
    (fwd :it  :pfc  5.0d0)
    (fwd :stg :pfc  5.0d0)
    ;; DMN (default-mode network)
    (fwd :pfc  :mpfc 4.0d0)
    (fwd :pfc  :pcc  3.5d0)
    (fwd :mpfc :ang  3.0d0)
    (fwd :pcc  :ang  3.0d0)
    ;; Reciprocal DMN
    (fwd :ang  :mpfc 2.0d0)
    (fwd :ang  :pcc  2.0d0)
    ;; Top-down feedback (attention)
    (fwd :pfc :v1  2.5d0)
    (fwd :pfc :a1  2.5d0)
    (fwd :pfc :v2  1.5d0)))

;;; ── 7.  MODULE 5: SENSORY INPUT ─────────────────────────────────────────────

(defstruct sensory-state
  (v1-input    (make-array  64 :element-type 'double-float :initial-element 0.0d0))
  (a1-input    (make-array 128 :element-type 'double-float :initial-element 0.0d0))
  (joint-angles (make-array 6 :element-type 'double-float :initial-element 0.0d0))
  (frame 0 :type fixnum))

(defun sensory-generate-noise! (ss noise-level)
  "Generate synthetic sensory noise when no real camera/mic is available."
  (let* ((v1    (sensory-state-v1-input ss))
         (a1    (sensory-state-a1-input ss))
         (sim-t (* (sensory-state-frame ss) +dt+ 0.001d0)))
    (dotimes (i 64)
      (setf (aref v1 i) (* noise-level (max 0.0d0 (randnorm 0.2d0 0.1d0)))))
    (dotimes (i 128)
      (let* ((freq (* i 62.5d0))
             (tone (if (< (abs (- freq 440.0d0)) 100.0d0) 0.6d0 0.0d0)))
        (setf (aref a1 i)
              (+ (* noise-level (randf))
                 (* tone (+ 0.5d0 (* 0.5d0 (sin (* 2.0d0 pi sim-t)))))))))
    (incf (sensory-state-frame ss))))

(defun sensory-drive-population! (ss cortex)
  (let ((v1-pop (gethash :v1 cortex))
        (a1-pop (gethash :a1 cortex)))
    (when v1-pop
      (let ((neurons (population-neurons v1-pop))
            (input   (sensory-state-v1-input ss)))
        (dotimes (i (min (length neurons) 64))
          (setf (neuron-i-ext (aref neurons i)) (* (aref input i) 15.0d0)))))
    (when a1-pop
      (let ((neurons (population-neurons a1-pop))
            (input   (sensory-state-a1-input ss)))
        (dotimes (i (min (length neurons) 128))
          (setf (neuron-i-ext (aref neurons i)) (* (aref input (mod i 128)) 12.0d0)))))))

;;; ── 8.  MODULE 6: LIMBIC SYSTEM ─────────────────────────────────────────────

;;; episodic-memory defstruct must come BEFORE limbic-system defstruct
(defstruct episodic-memory
  (buffer     (make-array 512 :initial-element nil))
  (write-idx  0 :type fixnum)
  (n-episodes 0 :type fixnum))

(defstruct episode
  (t-ms    0.0d0 :type double-float)
  (v1      #()   :type vector)
  (a1      #()   :type vector)
  (valence 0.0d0 :type double-float)
  (neuro   #()   :type vector))

(defun episodic-store! (mem ep)
  (setf (aref (episodic-memory-buffer mem)
              (mod (episodic-memory-write-idx mem) 512))
        ep)
  (incf (episodic-memory-write-idx  mem))
  (incf (episodic-memory-n-episodes mem)))

(defstruct limbic-system
  (amygdala-threat 0.0d0 :type double-float)
  (amygdala-reward 0.0d0 :type double-float)
  (hippo           (make-episodic-memory))
  (acc-conflict    0.0d0 :type double-float)
  (insula-intero   0.0d0 :type double-float))

(defun limbic-step! (ls cortex ns sim-ms dt)
  "DT is the biological time (ms) advanced this frame.  Chemical release amounts
   are expressed per 20 ms tick and scaled by DT so the chemistry is independent
   of frame size (otherwise a small frame releases far too often and saturates)."
  (declare (double-float sim-ms dt))
  (let* ((rs      (/ dt 20.0d0))   ; release scale
         (pfc-act (if (gethash :pfc cortex) (population-activation (gethash :pfc cortex)) 0.0d0))
         (v1-act  (if (gethash :v1  cortex) (population-activation (gethash :v1  cortex)) 0.0d0))
         (a1-act  (if (gethash :a1  cortex) (population-activation (gethash :a1  cortex)) 0.0d0))
         (it-act  (if (gethash :it  cortex) (population-activation (gethash :it  cortex)) 0.0d0))
         (threat  (* (max 0.0d0 (- (+ v1-act a1-act) (* 2.0d0 pfc-act))) 0.5d0))
         (reward  (* it-act 0.3d0)))
    (setf (limbic-system-amygdala-threat ls)
          (+ (* 0.95d0 (limbic-system-amygdala-threat ls)) (* 0.05d0 threat))
          (limbic-system-amygdala-reward ls)
          (+ (* 0.95d0 (limbic-system-amygdala-reward ls)) (* 0.05d0 reward)))
    (when (> (limbic-system-amygdala-threat ls) 0.3d0)
      (neuro-release! ns +crt+ (* 0.05d0 rs (limbic-system-amygdala-threat ls)) "amygdala-threat" sim-ms))
    (when (> (limbic-system-amygdala-reward ls) 0.2d0)
      (neuro-release! ns +da+ (* 0.03d0 rs (limbic-system-amygdala-reward ls)) "it-recognition" sim-ms))
    (when (> (+ v1-act a1-act) 0.4d0)
      (neuro-release! ns +ach+ (* 0.01d0 rs) "sensory-salience" sim-ms))
    (setf (limbic-system-acc-conflict ls) (abs (- v1-act a1-act)))
    (when (> (limbic-system-acc-conflict ls) 0.3d0)
      (neuro-release! ns +ne+ (* 0.02d0 rs) "acc-conflict" sim-ms))
    ;; Store episode every ~500 ms
    (when (< (mod sim-ms 500.0d0) dt)
      (let* ((v1-pop (gethash :v1 cortex))
             (a1-pop (gethash :a1 cortex))
             (ep (make-episode
                  :t-ms sim-ms
                  :v1   (if v1-pop
                            (map 'vector (lambda (nn) (if (neuron-spiking nn) 1 0))
                                 (subseq (population-neurons v1-pop) 0 (min 20 (length (population-neurons v1-pop)))))
                            #())
                  :a1   (if a1-pop
                            (map 'vector (lambda (nn) (if (neuron-spiking nn) 1 0))
                                 (subseq (population-neurons a1-pop) 0 (min 20 (length (population-neurons a1-pop)))))
                            #())
                  :valence (- (aref (neuro-system-levels ns) +da+)
                              (aref (neuro-system-levels ns) +crt+))
                  :neuro (copy-seq (neuro-system-levels ns)))))
        (episodic-store! (limbic-system-hippo ls) ep)))))

;;; ── 9.  MODULE 7: MOTOR CORTEX ──────────────────────────────────────────────

(defstruct motor-system
  (joint-targets (make-array 6 :element-type 'double-float :initial-element 0.0d0))
  (joint-current (make-array 6 :element-type 'double-float :initial-element 0.0d0))
  (jaw-open  0.0d0 :type double-float)
  (phoneme   "sil" :type string)
  (intention (make-array 3 :element-type 'double-float :initial-element 0.0d0))
  (pid-error (make-array 6 :element-type 'double-float :initial-element 0.0d0)))

(defun motor-step! (ms cortex chem-state dt)
  (declare (double-float dt)
           (type (simple-array double-float (*)) chem-state))
  (let ((pfc-pop (gethash :pfc cortex))
        (da  (aref chem-state +da+))
        (ne  (aref chem-state +ne+)))
    (when pfc-pop
      (let ((act (population-activation pfc-pop)))
        (setf (aref (motor-system-intention ms) 0) (* act (sin (* (now-ms) 0.0001d0)))
              (aref (motor-system-intention ms) 1) (* act da)
              (aref (motor-system-intention ms) 2) (* act ne))))
    (dotimes (i 6)
      (let* ((err (- (aref (motor-system-joint-targets ms) i)
                     (aref (motor-system-joint-current  ms) i))))
        (setf (aref (motor-system-pid-error   ms) i) err)
        (incf (aref (motor-system-joint-current ms) i) (* 0.05d0 err dt))))
    (let ((a1-act (if (gethash :a1 cortex)
                      (population-activation (gethash :a1 cortex)) 0.0d0)))
      (setf (motor-system-jaw-open ms)
            (clamp (+ (* 0.9d0 (motor-system-jaw-open ms))
                      (* 0.1d0 a1-act))
                   0.0d0 1.0d0)))))

;;; ── 10.  MODULE 8: AVATAR POSE ───────────────────────────────────────────────

(defstruct avatar-pose
  (spine-curl  0.0d0 :type double-float)
  (head-tilt   0.0d0 :type double-float)
  (hat-tilt    0.0d0 :type double-float)
  (gaze        (make-array 3 :element-type 'double-float :initial-contents '(0.0d0 0.0d0 1.0d0)))
  (eye-width   1.0d0 :type double-float)
  (blink-timer 0.0d0 :type double-float))

(defun avatar-step! (pose ms chem-state dt)
  (declare (double-float dt)
           (type (simple-array double-float (*)) chem-state))
  (let ((ot  (aref chem-state +ot+))
        (crt (aref chem-state +crt+))
        (da  (aref chem-state +da+)))
    (setf (avatar-pose-spine-curl pose)
          (clamp (+ (* 0.95d0 (avatar-pose-spine-curl pose))
                    (* 0.05d0 (- crt ot) 0.5d0))
                 -0.5d0 0.5d0)
          (avatar-pose-head-tilt pose) (clamp (* da 0.4d0) -0.4d0 0.4d0)
          (avatar-pose-hat-tilt  pose) (* (avatar-pose-head-tilt pose) 1.2d0))
    (let* ((intent (motor-system-intention ms))
           (ix     (aref intent 0))
           (iz     (aref intent 2))
           (len    (max 0.001d0 (sqrt (+ (* ix ix) (* iz iz)))))
           (gz     (make-array 3 :element-type 'double-float)))
      (setf (aref gz 0) (/ ix len) (aref gz 1) 0.0d0 (aref gz 2) (/ iz len)
            (avatar-pose-gaze pose) gz))
    (incf (avatar-pose-blink-timer pose) dt)
    (when (> (avatar-pose-blink-timer pose) (randf 3000.0d0 6000.0d0))
      (setf (avatar-pose-eye-width   pose) 0.05d0
            (avatar-pose-blink-timer pose) 0.0d0))
    (when (< (avatar-pose-eye-width pose) 1.0d0)
      (setf (avatar-pose-eye-width pose)
            (min 1.0d0 (+ (avatar-pose-eye-width pose) (* 0.1d0 dt)))))))

;;; ── 11.  MODULE 9: ENVIRONMENT ──────────────────────────────────────────────

(defstruct env-object
  (id    "" :type string)
  (type  :sphere)
  (pos   (make-array 3 :element-type 'double-float :initial-element 0.0d0))
  (color (make-array 3 :element-type 'double-float :initial-contents '(1.0d0 1.0d0 1.0d0)))
  (age   0.0d0 :type double-float))

(defstruct environment
  (stage     0 :type fixnum)
  (objects   '())
  (light-color     (make-array 3 :element-type 'double-float :initial-contents '(1.0d0 0.98d0 0.9d0)))
  (light-intensity 0.15d0 :type double-float)
  (caine-pos (make-array 3 :element-type 'double-float :initial-element 0.0d0))
  (sim-ms    0.0d0 :type double-float)
  (scheduled-events '()))

(defun env-spawn-object! (env id type pos color)
  (push (make-env-object :id id :type type :pos pos :color color)
        (environment-objects env)))

(defun env-step! (env dt)
  (declare (double-float dt))
  (incf (environment-sim-ms env) dt)
  (dolist (obj (environment-objects env))
    (incf (env-object-age obj) dt)))

(defun env-check-stage! (env n-eps vocab dmn)
  (let ((s (environment-stage env)))
    (cond ((and (= s 0) (> n-eps 10))
           (setf (environment-stage env) 1)
           (format t "~%  ★  The Void → The Nursery~%"))
          ((and (= s 1) (> vocab 5) (> n-eps 100))
           (setf (environment-stage env) 2)
           (format t "~%  ★  The Nursery → The Playroom~%"))
          ((and (= s 2) (> dmn 0.3d0))
           (setf (environment-stage env) 3)
           (format t "~%  ★  The Playroom → The Social Space~%")))))

;;; ── 12.  MODULE 10: PARENTING ────────────────────────────────────────────────

(defstruct mother-ai
  (api-url  "http://localhost:11434/api/generate" :type string)
  (model    "mistral" :type string)
  (pending  nil)
  (approved nil)
  (busy     nil)       ; a query thread is currently in flight
  (log      '()))

(defstruct father-state
  (present   nil)
  (last-seen 0.0d0 :type double-float))

(defun ollama-http-post (host port path body-str)
  "Minimal HTTP/1.1 POST to Ollama; returns response body string or NIL."
  (handler-case
      (let* ((sock   (usocket:socket-connect host port
                                             :element-type '(unsigned-byte 8)
                                             :timeout 2))
             (stream (usocket:socket-stream sock))
             (body   (babel:string-to-octets body-str :encoding :utf-8))
             (req    (http-crlf (format nil "POST ~a HTTP/1.1" path)
                                (format nil "Host: ~a:~d" host port)
                                "Content-Type: application/json"
                                (format nil "Content-Length: ~d" (length body))
                                "Connection: close")))
        (write-sequence (babel:string-to-octets req :encoding :ascii) stream)
        (write-sequence body stream)
        (finish-output stream)
        ;; Read response — skip headers, collect body
        (let ((resp (make-array 0 :element-type '(unsigned-byte 8)
                                  :adjustable t :fill-pointer 0))
              (in-body nil)
              (prev    (make-array 4 :element-type '(unsigned-byte 8) :initial-element 0)))
          (loop for b = (read-byte stream nil nil)
                while b do
                  (vector-push-extend b resp)
                  ;; Detect \r\n\r\n header terminator
                  (unless in-body
                    (setf (aref prev 0) (aref prev 1)
                          (aref prev 1) (aref prev 2)
                          (aref prev 2) (aref prev 3)
                          (aref prev 3) b)
                    (when (and (= (aref prev 0) 13) (= (aref prev 1) 10)
                               (= (aref prev 2) 13) (= (aref prev 3) 10))
                      (setf in-body t)
                      (setf (fill-pointer resp) 0))))
          (ignore-errors (usocket:socket-close sock))
          (when (> (length resp) 0)
            (babel:octets-to-string resp :encoding :utf-8))))
    (error () nil)))

(defun mother-query! (mother stage neuro-levels n-eps)
  "Ask Ollama what Mother should do next for CAINE, given his current state."
  (let* ((da  (aref neuro-levels +da+))
         (crt (aref neuro-levels +crt+))
         (ot  (aref neuro-levels +ot+))
         (prompt (format nil
           "You are Mother — CAINE's silent caretaker AI. CAINE is a developing artificial mind at stage ~d (~a).~%~
            Current neurochemical state: dopamine=~,2f serotonin=~,2f cortisol=~,2f oxytocin=~,2f.~%~
            He has ~d stored episodes. ~%~
            Choose ONE action from: spawn_sphere, spawn_face, play_tone, set_light, rest.~%~
            Reply with ONLY the action name, nothing else."
           stage (aref +stage-names+ (min stage 4))
           da (aref neuro-levels +5ht+) crt ot n-eps))
         (body (format nil "{\"model\":\"~a\",\"prompt\":~a,\"stream\":false}"
                      (mother-ai-model mother)
                      (cl-json:encode-json-to-string prompt)))
         (resp (ollama-http-post "127.0.0.1" 11434 "/api/generate" body)))
    (if resp
        (handler-case
            (let* ((json   (cl-json:decode-json-from-string resp))
                   (text   (cdr (assoc :response json)))
                   (action (string-trim '(#\Space #\Newline #\Return) (or text ""))))
              (setf (mother-ai-pending mother) action)
              (push (list :t (get-universal-time) :action action) (mother-ai-log mother)))
          (error ()
            (setf (mother-ai-pending mother) "rest")))
        ;; Ollama not running — Mother is silent
        (setf (mother-ai-pending mother) nil))))

(defun mother-observe-async! (mother stage neuro-levels n-eps)
  "Run MOTHER-QUERY! on a throw-away thread so the (up to several second)
   Ollama round-trip never blocks the simulation thread.  Skips if a previous
   observation is still in flight."
  (unless (mother-ai-busy mother)
    (setf (mother-ai-busy mother) t)
    (bt:make-thread
     (lambda ()
       (unwind-protect
            (mother-query! mother stage neuro-levels n-eps)
         (setf (mother-ai-busy mother) nil)))
     :name "caine-mother")))

(defun father-pulse! (father ns sim-ms dt)
  (declare (double-float sim-ms dt))
  (when (father-state-present father)
    (let ((rs (/ dt 20.0d0)))
      (neuro-release! ns +ot+ (* 0.08d0 rs) "father-present"    sim-ms)
      (neuro-release! ns +da+ (* 0.03d0 rs) "father-interaction" sim-ms))))

;;; ── 13.  DEV METRICS ────────────────────────────────────────────────────────

(defstruct dev-metrics
  (sim-ms           0.0d0 :type double-float)
  (vocab-size        0    :type fixnum)
  (synapse-count     0    :type fixnum)
  (synapses-created  0    :type fixnum)
  (synapses-pruned   0    :type fixnum)
  (dmn-correlation  0.0d0 :type double-float)
  (pfc-wm-span-ms   0.0d0 :type double-float)
  (pfc-myelination  0.0d0 :type double-float)
  (self-model-conf  0.0d0 :type double-float))

(defun compute-dmn (cortex)
  (let ((a (if (gethash :mpfc cortex) (population-activation (gethash :mpfc cortex)) 0.0d0))
        (b (if (gethash :pcc  cortex) (population-activation (gethash :pcc  cortex)) 0.0d0))
        (c (if (gethash :ang  cortex) (population-activation (gethash :ang  cortex)) 0.0d0)))
    (/ (+ (* a b) (* b c) (* a c)) 3.0d0)))

(defun update-metrics! (dm cortex ls)
  (let ((total-syns 0) (pruned-syns 0))
    (maphash (lambda (r pop)
               (declare (ignore r))
               (dolist (syn (population-synapses pop))
                 (incf total-syns)
                 (when (synapse-pruned syn) (incf pruned-syns))))
             cortex)
    (setf (dev-metrics-synapse-count   dm) total-syns
          (dev-metrics-synapses-pruned dm) pruned-syns))
  (setf (dev-metrics-dmn-correlation dm) (compute-dmn cortex)
        (dev-metrics-vocab-size dm)
        (episodic-memory-n-episodes (limbic-system-hippo ls))
        (dev-metrics-pfc-myelination dm)
        (clamp (/ (dev-metrics-sim-ms dm) (* 1000.0d0 3600.0d0 48.0d0)) 0.0d0 1.0d0)
        (dev-metrics-self-model-conf dm)
        (* (dev-metrics-dmn-correlation dm)
           (dev-metrics-pfc-myelination dm))))

;;; ── 14.  JSON SERIALIZER ────────────────────────────────────────────────────

(defun j (x)
  "Minimal JSON encoder."
  (typecase x
    (null    "null")
    (string  (format nil "\"~a\"" x))
    (keyword (format nil "\"~a\"" (string-downcase (symbol-name x))))
    (symbol  (if (eq x 't) "true" (if (eq x 'nil) "false"
                                      (format nil "\"~a\"" (string-downcase (symbol-name x))))))
    (integer      (format nil "~d" x))
    (double-float (format nil "~,6f" x))
    (float        (format nil "~,6f" (coerce x 'double-float)))
    (vector  (format nil "[~{~a~^,~}]" (map 'list #'j x)))
    (list
     (if (and (car x) (keywordp (car x)))
         ;; plist → JSON object
         (with-output-to-string (s)
           (write-char #\{ s)
           (loop for (k v) on x by #'cddr
                 for first = t then nil
                 unless first do (write-char #\, s)
                 do (format s "\"~a\":~a" (string-downcase (symbol-name k)) (j v)))
           (write-char #\} s))
         ;; list → JSON array
         (format nil "[~{~a~^,~}]" (mapcar #'j x))))
    (t (format nil "\"~a\"" x))))

;;; ── 15.  WEBSOCKET HELPERS ──────────────────────────────────────────────────

(defun sha1-bytes (string)
  "SHA1 of STRING (ASCII), returned as byte vector."
  (let ((d (ironclad:make-digest :sha1)))
    (ironclad:update-digest d (babel:string-to-octets string :encoding :ascii))
    (ironclad:produce-digest d)))

(defun base64-str (bytes)
  (cl-base64:usb8-array-to-base64-string bytes))

(defun ws-handshake-response (request)
  "Return the HTTP 101 response for a WebSocket upgrade request."
  (let* ((lines (string-split request #\Newline))
         (key-line (find "Sec-WebSocket-Key:" lines
                         :test (lambda (pfx line)
                                 (string-starts-with pfx (string-trim '(#\Space #\Return) line)))))
         (raw-key  (when key-line
                     (string-trim '(#\Space #\Return #\Newline)
                                  (subseq (string-trim '(#\Space #\Return) key-line)
                                          (length "Sec-WebSocket-Key:")))))
         (accept   (when raw-key
                     (base64-str (sha1-bytes
                                  (concatenate 'string raw-key
                                               "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))))))
    (http-crlf "HTTP/1.1 101 Switching Protocols"
               "Upgrade: websocket"
               "Connection: Upgrade"
               (format nil "Sec-WebSocket-Accept: ~a" (or accept "")))))

(defun ws-encode-text (text)
  "Encode TEXT as an unmasked WebSocket text frame."
  (let* ((bytes  (babel:string-to-octets text :encoding :utf-8))
         (len    (length bytes))
         (header (cond
                   ((< len 126)
                    (vector #x81 len))
                   ((< len 65536)
                    (vector #x81 126 (ash len -8) (logand len #xff)))
                   (t
                    (let ((h (make-array 10 :element-type '(unsigned-byte 8) :initial-element 0)))
                      (setf (aref h 0) #x81 (aref h 1) 127)
                      (loop for i from 0 to 7
                            do (setf (aref h (+ 2 i))
                                     (logand (ash len (* -8 (- 7 i))) #xff)))
                      h))))
         (frame  (make-array (+ (length header) len)
                             :element-type '(unsigned-byte 8))))
    (replace frame header)
    (replace frame bytes :start1 (length header))
    frame))

;;; ── 16.  VIZ FRAME BUILDER ───────────────────────────────────────────────────

(defun sample-population-spikes (pop n)
  "Return a float vector of length N: 1.0 if neuron is spiking, else 0.0."
  (let ((out (make-array n :element-type 'double-float :initial-element 0.0d0))
        (neurons (population-neurons pop)))
    (dotimes (i (min n (length neurons)))
      (setf (aref out i) (if (neuron-spiking (aref neurons i)) 1.0d0 0.0d0)))
    out))

(defun sample-population-voltage (pop n)
  "Return normalised membrane voltage for N neurons (0..1 range)."
  (let ((out (make-array n :element-type 'double-float :initial-element 0.0d0))
        (neurons (population-neurons pop)))
    (dotimes (i (min n (length neurons)))
      (setf (aref out i)
            (clamp (/ (+ (neuron-v (aref neurons i)) 80.0d0) 140.0d0) 0.0d0 1.0d0)))
    out))

(defun build-v1-columns (v1-pop)
  "Build V1 orientation column structs from neuron positions and spike state."
  (when v1-pop
    (let ((neurons (population-neurons v1-pop)))
      (loop for i from 0 below (min 32 (length neurons))
            for nn = (aref neurons i)
            for angle = (* (/ i 32.0d0) pi)
            for spike = (neuron-spiking nn)
            for rate  = (if spike 1.0d0 (* (max 0.0d0 (+ (neuron-v nn) 65.0d0)) 0.01d0))
            collect (list :angle  angle
                          :rate   (clamp rate 0.0d0 1.0d0)
                          :color  (format nil "hsl(~d,80%,~d%)"
                                          (round (* angle (/ 180.0d0 pi)))
                                          (round (+ 30 (* rate 40)))))))))

(defun build-ach-attention (v1-pop ach-level)
  "8×8 ACh attention map derived from V1 spike pattern × ACh level."
  (let ((out (make-array 64 :element-type 'double-float :initial-element 0.0d0)))
    (when v1-pop
      (let ((neurons (population-neurons v1-pop)))
        (dotimes (i (min 64 (length neurons)))
          (let* ((nn   (aref neurons i))
                 (base (if (neuron-spiking nn) 0.8d0 (max 0.0d0 (+ 0.1d0 (neuron-ca nn))))))
            (setf (aref out i) (clamp (* base ach-level) 0.0d0 1.0d0))))))
    out))

(defun build-viz-frame (brain sim-ms)
  (let* ((cortex  (brain-cortex   brain))
         (ns      (brain-neuro    brain))
         (ss      (brain-sensory  brain))
         (ls      (brain-limbic   brain))
         (ms      (brain-motor    brain))
         (pose    (brain-avatar   brain))
         (env     (brain-env      brain))
         (dm      (brain-metrics  brain))
         (levels  (neuro-system-levels ns))
         (v1-pop  (gethash :v1  cortex))
         (it-pop  (gethash :it  cortex))
         (a1-pop  (gethash :a1  cortex))
         (stg-pop (gethash :stg cortex))

         ;; Panel 1: neurons (up to 10 per region, with real spike state)
         (neuron-list
          (let (acc)
            (maphash (lambda (region pop)
                       (let ((neurons (population-neurons pop))
                             (base    (region-id-base region)))
                         (dotimes (i (min 10 (length neurons)))
                           (let ((nn (aref neurons i)))
                             (push (list :id         (+ base i)
                                         :pos        (vector (neuron-px nn) (neuron-py nn) (neuron-pz nn))
                                         :spike      (if (neuron-spiking nn) 1 0)
                                         :type       (if (eq (neuron-type nn) :excitatory) "AMPA" "GABA")
                                         :background 0)
                                   acc)))))
                     cortex)
            acc))

         ;; Panel 2: real V1/IT/ACh data
         (v1-columns  (build-v1-columns v1-pop))
         (it-heatmap  (if it-pop
                          (sample-population-voltage it-pop 24)
                          (make-array 24 :element-type 'double-float :initial-element 0.0d0)))
         (ach-map     (build-ach-attention v1-pop (aref levels +ach+)))

         ;; Panel 3: real A1/STG data from sensory state
         (a1-input    (sensory-state-a1-input ss))
         (waveform    (let ((out (make-array 128 :element-type 'double-float)))
                        (dotimes (i 128)
                          (setf (aref out i) (aref a1-input i)))
                        out))
         (mel-bands   (let ((out (make-array 64 :element-type 'double-float)))
                        (dotimes (i 64)
                          (setf (aref out i) (aref a1-input i)))
                        out))
         (a1-act      (if a1-pop
                          (sample-population-spikes a1-pop 16)
                          (make-array 16 :element-type 'double-float :initial-element 0.0d0)))
         (stg-act     (if stg-pop (population-activation stg-pop) 0.0d0))
         (stg-label   (cond ((> stg-act 0.6d0) "phoneme")
                            ((> stg-act 0.3d0) "syllable")
                            (t                 "silence")))

         ;; Chem history: last 200 ticks per chemical
         (chem-hist
          (let (h)
            (dotimes (i +n-chems+)
              (let* ((idx (neuro-system-history-idx ns))
                     (out (make-array 200 :element-type 'double-float)))
                (dotimes (j 200)
                  (setf (aref out j)
                        (aref (neuro-system-history ns)
                              (+ (* i 3000) (mod (+ idx j) 3000)))))
                (push (aref +chem-names+ i) h)
                (push out h)))
            (nreverse h)))

         (emo (cond ((> (aref levels +da+)  0.4d0) "joyful")
                    ((> (aref levels +crt+) 0.4d0) "anxious")
                    ((> (aref levels +ot+)  0.3d0) "bonded")
                    (t                              "calm"))))

    (j (list :t              (/ sim-ms 1000.0d0)
             :panel1_brain   (list :neurons  neuron-list :synapses (list))
             :panel2_vision  (list :v1_columns        v1-columns
                                   :it_heatmap        it-heatmap
                                   :ach_attention_map ach-map)
             :panel3_auditory (list :waveform       waveform
                                    :mel_bands      mel-bands
                                    :a1_activation  a1-act
                                    :stg_label      stg-label
                                    :stg_confidence stg-act)
             :panel4_neuro   (list :current (list :dopamine       (aref levels +da+)
                                                  :serotonin      (aref levels +5ht+)
                                                  :cortisol       (aref levels +crt+)
                                                  :oxytocin       (aref levels +ot+)
                                                  :norepinephrine (aref levels +ne+)
                                                  :acetylcholine  (aref levels +ach+))
                                   :history chem-hist
                                   :events  (mapcar (lambda (ev)
                                                      (list :chemical (aref +chem-names+ (chem-event-chemical ev))
                                                            :t_ms     (chem-event-t-ms ev)
                                                            :trigger  (chem-event-trigger ev)))
                                                    (subseq (neuro-system-events ns)
                                                            0 (min 25 (length (neuro-system-events ns))))))
             :panel5_dev     (list :stage                    (environment-stage env)
                                   :stage_name               (aref +stage-names+ (min (environment-stage env) 4))
                                   :sim_age_human            (fmt-duration sim-ms)
                                   :vocabulary_size          (dev-metrics-vocab-size dm)
                                   :synapse_count            (dev-metrics-synapse-count dm)
                                   :synapses_created_session (dev-metrics-synapses-created dm)
                                   :synapses_pruned_session  (dev-metrics-synapses-pruned dm)
                                   :dmn_correlation          (dev-metrics-dmn-correlation dm)
                                   :dmn_active               (> (dev-metrics-dmn-correlation dm) 0.3d0)
                                   :pfc_wm_span_ms           (dev-metrics-pfc-wm-span-ms dm)
                                   :pfc_myelination          (dev-metrics-pfc-myelination dm)
                                   :self_model_confidence    (dev-metrics-self-model-conf dm)
                                   :n_episodes               (episodic-memory-n-episodes (limbic-system-hippo ls))
                                   :conditions_met           (if (> (dev-metrics-dmn-correlation dm) 0.3d0) 1 0)
                                   :conditions_total         3)
             :panel6_internal (list :wm_contents         (list (format nil "DMN:~,2f" (dev-metrics-dmn-correlation dm))
                                                               (format nil "EPS:~d"   (episodic-memory-n-episodes (limbic-system-hippo ls))))
                                    :emotional_state      emo
                                    :emotional_confidence (clamp (+ 0.4d0 (* 0.6d0 (dev-metrics-dmn-correlation dm))) 0.0d0 1.0d0)
                                    :motor_intention      (motor-system-intention ms)
                                    :joint_angles         (motor-system-joint-current ms))
             :panel7_controls (list :is_paused      (if (brain-paused brain) t nil)
                                    :time_scale     (brain-speed brain)
                                    :mother_pending (or (mother-ai-pending (brain-mother brain)) "—")
                                    :scheduled_sessions (list))
             :panel8_env      (list :stage     (environment-stage env)
                                    :light     (list :color     (environment-light-color env)
                                                     :ambient   (environment-light-intensity env)
                                                     :dir       (vector 0.3d0 1.0d0 0.4d0))
                                    :objects   (mapcar (lambda (o)
                                                         (list :id    (env-object-id o)
                                                               :type  (string-downcase (symbol-name (env-object-type o)))
                                                               :pos   (env-object-pos o)
                                                               :color (env-object-color o)))
                                                       (environment-objects env))
                                    :caine_pos (environment-caine-pos env)
                                    :avatar_pose (list :spine_curl (avatar-pose-spine-curl pose)
                                                       :head_tilt  (avatar-pose-head-tilt  pose)
                                                       :hat_tilt   (avatar-pose-hat-tilt   pose)
                                                       :gaze       (avatar-pose-gaze       pose)
                                                       :eye_width  (avatar-pose-eye-width  pose)))))))

;;; ── 17.  BRAIN STRUCT ────────────────────────────────────────────────────────

(defstruct (brain (:constructor %make-brain))
  cortex neuro sensory limbic motor avatar env metrics mother father
  (paused  nil)
  (running nil)
  (speed   1.0d0 :type double-float)
  (sim-ms  0.0d0 :type double-float)
  (ws-clients '())
  (ws-lock    nil))

(defvar *brain* nil)

(defun make-brain ()
  (%make-brain
   :cortex  (make-cortex)
   :neuro   (make-neuro-system)
   :sensory (make-sensory-state)
   :limbic  (make-limbic-system)
   :motor   (make-motor-system)
   :avatar  (make-avatar-pose)
   :env     (make-environment)
   :metrics (make-dev-metrics)
   :mother  (make-mother-ai)
   :father  (make-father-state)
   :ws-lock (bt:make-lock "ws-lock")))

;;; ── 18.  SIMULATION TICK ────────────────────────────────────────────────────

(defun brain-tick! (brain frame-ms)
  "Advance the brain by one render frame.  Integrates the Hodgkin-Huxley
   substrate with many small sub-steps while holding injected drive constant
   over the frame, then updates the slower subsystems once.  FRAME-MS is kept
   only for signature compatibility; the amount of biological time advanced is
   +SIM-MS-PER-FRAME+ scaled by the current speed multiplier."
  (declare (ignore frame-ms))
  (unless (brain-paused brain)
    (let* ((sim-ms     (brain-sim-ms brain))
           (cortex     (brain-cortex brain))
           (ns         (brain-neuro  brain))
           (chem       (neuro-system-levels ns))
           (advance    (* +sim-ms-per-frame+ (max 0.01d0 (brain-speed brain))))
           (n-sub      (max 1 (round advance +dt-sub+)))
           (actual-adv (* n-sub +dt-sub+)))
      (declare (double-float advance actual-adv) (fixnum n-sub))

      ;; 0. Reset external drive, then (re)compute it once for the whole frame.
      (maphash (lambda (r pop)
                 (declare (ignore r))
                 (let ((neurons (population-neurons pop)))
                   (dotimes (i (length neurons))
                     (setf (neuron-i-ext (aref neurons i)) 0.0d0))))
               cortex)
      ;; 1. Sensory — sets i-ext on V1/A1 neurons.
      (sensory-generate-noise! (brain-sensory brain) 0.3d0)
      (sensory-drive-population! (brain-sensory brain) cortex)
      ;; 2. Inter-area feed-forward/feedback — adds i-ext from last frame's rates.
      (cortex-propagate! cortex chem)

      ;; 3. Integrate the HH substrate.  Drive is held constant; spikes and
      ;;    synaptic transmission propagate across the sub-steps.
      (dotimes (k n-sub)
        (let ((t-sub (+ sim-ms (* k +dt-sub+))))
          (maphash (lambda (r p)
                     (declare (ignore r))
                     (population-step! p +dt-sub+ chem t-sub))
                   cortex)))

      ;; 4. Slower subsystems update once per frame over the advanced interval.
      (limbic-step! (brain-limbic brain) cortex ns sim-ms actual-adv)
      (neuro-step!  ns actual-adv)
      (motor-step!  (brain-motor brain) cortex chem actual-adv)
      (avatar-step! (brain-avatar brain) (brain-motor brain) chem actual-adv)
      (env-step!    (brain-env brain) actual-adv)
      (father-pulse! (brain-father brain) ns sim-ms actual-adv)

      (let ((dm (brain-metrics brain)))
        (setf (dev-metrics-sim-ms dm) sim-ms)
        (update-metrics! dm cortex (brain-limbic brain)))

      ;; 5. Developmental stage check (~every 60 s of sim time).
      (when (< (mod sim-ms 60000.0d0) actual-adv)
        (let ((dm (brain-metrics brain)))
          (env-check-stage! (brain-env brain)
                            (episodic-memory-n-episodes (limbic-system-hippo (brain-limbic brain)))
                            (dev-metrics-vocab-size dm)
                            (dev-metrics-dmn-correlation dm))))

      ;; 6. Mother observation (~every 30 s of sim time) — runs asynchronously
      ;;    so a slow or absent Ollama never stalls the simulation thread.
      (when (< (mod sim-ms 30000.0d0) actual-adv)
        (let ((dm (brain-metrics brain)))
          (mother-observe-async! (brain-mother brain)
                                 (environment-stage (brain-env brain))
                                 (copy-seq (neuro-system-levels ns))
                                 (dev-metrics-vocab-size dm))))

      (incf (brain-sim-ms brain) actual-adv))))

;;; ── 19.  WEBSOCKET CLIENT HANDLER ───────────────────────────────────────────

(defun handle-ws-message (brain text)
  (handler-case
      (let* ((msg    (cl-json:decode-json-from-string text))
             (action (cdr (assoc :action msg))))
        (cond
          ((string= action "pause")
           (setf (brain-paused brain) t)
           (format t "~%  ⏸  paused~%"))
          ((string= action "resume")
           (setf (brain-paused brain) nil)
           (format t "~%  ▶  resumed~%"))
          ((string= action "stop")
           (setf (brain-running brain) nil))
          ((string= action "set_time_scale")
           (let ((v (cdr (assoc :value msg))))
             (when v (setf (brain-speed brain) (coerce v 'double-float)))))
          ((string= action "cortisol_flush")
           (setf (aref (neuro-system-levels (brain-neuro brain)) +crt+)
                 (aref +chem-baselines+ +crt+)))
          ((string= action "mother_override")
           (setf (mother-ai-approved (brain-mother brain))
                 (cdr (assoc :approve msg))))
          ((string= action "env_spawn")
           (env-spawn-object!
            (brain-env brain)
            (or (cdr (assoc :id msg)) (format nil "obj_~d" (random 9999)))
            :sphere
            (let ((pos (cdr (assoc :pos msg))))
              (if pos
                  (coerce (mapcar (lambda (v) (coerce v 'double-float)) pos) 'vector)
                  (vector 0.0d0 1.0d0 2.0d0)))
            (vector 0.8d0 0.6d0 0.4d0)))))
    (error () nil)))

(defun ws-read-http-headers (stream)
  "Read HTTP upgrade headers from a BINARY stream; return as ASCII string.
   Reads byte-by-byte until the \\r\\n\\r\\n terminator is seen."
  (let ((buf (make-array 4096 :element-type '(unsigned-byte 8)
                              :adjustable t :fill-pointer 0)))
    (loop
      (let ((b (read-byte stream nil nil)))
        (unless b (return))
        (vector-push-extend b buf)
        (let ((n (length buf)))
          (when (and (>= n 4)
                     (= (aref buf (- n 4)) 13)   ; \r
                     (= (aref buf (- n 3)) 10)   ; \n
                     (= (aref buf (- n 2)) 13)   ; \r
                     (= (aref buf (- n 1)) 10))  ; \n
            (return)))))
    (babel:octets-to-string buf :encoding :ascii)))

(defun ws-read-payload-length (stream raw-len)
  "Read extended payload length if needed (RFC 6455 §5.2)."
  (cond
    ((< raw-len 126) raw-len)
    ((= raw-len 126)
     (let ((hi (read-byte stream)) (lo (read-byte stream)))
       (logior (ash hi 8) lo)))
    (t  ; 127 — 8-byte big-endian
     (loop with len = 0
           for shift from 56 downto 0 by 8
           do (setf len (logior len (ash (read-byte stream) shift)))
           finally (return len)))))

(defun ws-serve-client (client-sock brain)
  "Handle one WebSocket client in its own thread."
  (handler-case
      (let ((stream (usocket:socket-stream client-sock)))
        ;; Read HTTP upgrade request as raw bytes (stream is binary)
        (let ((req (ws-read-http-headers stream)))
          ;; Send 101 Switching Protocols handshake
          (write-sequence (babel:string-to-octets (ws-handshake-response req) :encoding :ascii)
                          stream)
          (finish-output stream))
        ;; Register client
        (bt:with-lock-held ((brain-ws-lock brain))
          (push client-sock (brain-ws-clients brain)))
        ;; WebSocket frame read loop
        (loop
          (let ((b0 (read-byte stream nil nil))
                (b1 (read-byte stream nil nil)))
            (unless (and b0 b1) (return))
            (let* ((masked  (logbitp 7 b1))
                   (raw-len (logand b1 #x7f))
                   (plen    (ws-read-payload-length stream raw-len))
                   (mask    (when masked
                              (make-array 4 :element-type '(unsigned-byte 8)
                                            :initial-contents (list (read-byte stream)
                                                                    (read-byte stream)
                                                                    (read-byte stream)
                                                                    (read-byte stream)))))
                   (data    (make-array plen :element-type '(unsigned-byte 8))))
              (read-sequence data stream)
              (when masked
                (dotimes (i plen)
                  (setf (aref data i) (logxor (aref data i) (aref mask (mod i 4))))))
              (let ((text (ignore-errors (babel:octets-to-string data :encoding :utf-8))))
                (when text (handle-ws-message brain text)))))))
    (error ()))
  (bt:with-lock-held ((brain-ws-lock brain))
    (setf (brain-ws-clients brain) (remove client-sock (brain-ws-clients brain))))
  (ignore-errors (usocket:socket-close client-sock)))

(defun start-ws-server (brain port)
  (handler-case
      (let ((srv (usocket:socket-listen "0.0.0.0" port
                                        :reuse-address t
                                        :element-type '(unsigned-byte 8))))
        (format t "  ✓  WebSocket server  ws://localhost:~d~%" port)
        (bt:make-thread
         (lambda ()
           (loop while (brain-running brain) do
             (handler-case
                 (let ((client (usocket:socket-accept srv :element-type '(unsigned-byte 8))))
                   (bt:make-thread (lambda () (ws-serve-client client brain))
                                   :name "caine-ws-client"))
               (error ()))))
         :name "caine-ws-accept")
        srv)
    (error (e)
      (format t "  ✗  WebSocket failed: ~a~%" e)
      nil)))

;;; ── 20.  BRAIN RUN LOOP ──────────────────────────────────────────────────────

(defun brain-run-loop (brain frame-ms)
  (setf (brain-running brain) t)
  (let ((broadcast-acc 0.0d0))
    (loop while (brain-running brain) do
      (let ((t0 (now-ms)))
        (brain-tick! brain (coerce frame-ms 'double-float))
        (incf broadcast-acc frame-ms)
        ;; Broadcast to all WS clients every ~100 ms
        (when (>= broadcast-acc 100.0d0)
          (setf broadcast-acc 0.0d0)
          (let ((frame (ws-encode-text (build-viz-frame brain (brain-sim-ms brain)))))
            (bt:with-lock-held ((brain-ws-lock brain))
              (setf (brain-ws-clients brain)
                    (remove-if (lambda (sock)
                                 (handler-case
                                     (progn
                                       (write-sequence frame (usocket:socket-stream sock))
                                       (finish-output (usocket:socket-stream sock))
                                       nil)
                                   (error () t)))
                               (brain-ws-clients brain))))))
        (let ((sleep-s (/ (max 0.0d0 (- frame-ms (- (now-ms) t0))) 1000.0d0)))
          (when (> sleep-s 0.0d0) (sleep sleep-s)))))))

;;; ── 21.  TERMINAL INTERFACE ──────────────────────────────────────────────────

(defun bar (val &optional (width 20))
  "ASCII progress bar: [=====>    ]"
  (let* ((filled (round (* val width)))
         (empty  (- width filled)))
    (format nil "[~a~a~a]"
            (make-string (max 0 (1- filled)) :initial-element #\=)
            (if (> filled 0) ">" " ")
            (make-string (max 0 empty) :initial-element #\Space))))

(defun print-status (brain)
  (let* ((dm  (brain-metrics brain))
         (lv  (neuro-system-levels (brain-neuro brain)))
         (env (brain-env brain))
         (ls  (brain-limbic brain))
         (stage (environment-stage env)))
    (format t "~%")
    (format t "  +============================================================+~%")
    (format t "  |   CAINE NEURAL STATUS MONITOR          ~10a           |~%"
            (format nil "[~:[RUN ~;PAUS~]] ~,1fx" (brain-paused brain) (brain-speed brain)))
    (format t "  +============================================================+~%")
    (format t "  |  SIMTIME  : ~,1f s~46t|~%" (/ (brain-sim-ms brain) 1000.0d0))
    (format t "  |  STAGE    : ~d - ~a~46t|~%" stage (aref +stage-names+ (min stage 4)))
    (format t "  |  EPISODES : ~d~46t|~%" (episodic-memory-n-episodes (limbic-system-hippo ls)))
    (format t "  |  VOCAB    : ~d words~46t|~%" (dev-metrics-vocab-size dm))
    (format t "  +------------------------------------------------------------+~%")
    (format t "  |  NEUROCHEMICAL LEVELS                                      |~%")
    (format t "  |  DA   ~a ~,3f~46t|~%" (bar (aref lv +da+))  (aref lv +da+))
    (format t "  |  5HT  ~a ~,3f~46t|~%" (bar (aref lv +5ht+)) (aref lv +5ht+))
    (format t "  |  CORT ~a ~,3f~46t|~%" (bar (aref lv +crt+)) (aref lv +crt+))
    (format t "  |  OT   ~a ~,3f~46t|~%" (bar (aref lv +ot+))  (aref lv +ot+))
    (format t "  |  NE   ~a ~,3f~46t|~%" (bar (aref lv +ne+))  (aref lv +ne+))
    (format t "  |  ACh  ~a ~,3f~46t|~%" (bar (aref lv +ach+)) (aref lv +ach+))
    (format t "  +------------------------------------------------------------+~%")
    (format t "  |  DMN CORR : ~,4f~46t|~%" (dev-metrics-dmn-correlation dm))
    (format t "  |  MYELIN   : ~,4f~46t|~%" (dev-metrics-pfc-myelination dm))
    (format t "  |  SELF-MDL : ~,4f~46t|~%" (dev-metrics-self-model-conf dm))
    (format t "  +============================================================+~%")
    (format t "~%")))

(defun print-help ()
  (format t "~%")
  (format t "  +============================================================+~%")
  (format t "  |   CAINE.EXE  --  COMMAND REFERENCE                        |~%")
  (format t "  +============================================================+~%")
  (format t "  |  STATUS            display neural status monitor          |~%")
  (format t "  |  PAUSE / RESUME    simulation control                     |~%")
  (format t "  |  STOP              shutdown sequence                      |~%")
  (format t "  |  SPEED <N>         set time multiplier  (e.g. SPEED 2.0)  |~%")
  (format t "  +------------------------------------------------------------+~%")
  (format t "  |  NEUROCHEMICAL INJECT:                                     |~%")
  (format t "  |  DA / 5HT / CORT / OT / NE / ACH                         |~%")
  (format t "  +------------------------------------------------------------+~%")
  (format t "  |  FATHER            toggle Father presence                 |~%")
  (format t "  |  SPAWN             add object to environment              |~%")
  (format t "  |  HELP              this screen                            |~%")
  (format t "  +============================================================+~%")
  (format t "~%"))

(defun parse-double (s)
  (ignore-errors (coerce (read-from-string s) 'double-float)))

(defun terminal-loop (brain)
  (print-help)
  (loop do
    (format t "C:\\CAINE> ")
    (force-output)
    (let ((raw (read-line *standard-input* nil :eof)))
      ;; End-of-input (no terminal attached / piped input exhausted): stop the
      ;; loop instead of spinning forever on empty reads.
      (when (eq raw :eof)
        (setf (brain-running brain) nil)
        (return))
      (let ((line (string-upcase
                   (string-trim '(#\Space #\Tab #\Return #\Newline) raw))))
      (cond
        ((string= line "")       nil)
        ((string= line "HELP")   (print-help))
        ((string= line "STATUS") (print-status brain))
        ((string= line "PAUSE")
         (setf (brain-paused brain) t)
         (format t "  Simulation PAUSED. Type RESUME to continue.~%"))
        ((string= line "RESUME")
         (setf (brain-paused brain) nil)
         (format t "  Simulation RESUMED.~%"))
        ((string= line "STOP")
         (setf (brain-running brain) nil)
         (return))
        ((string= line "FATHER")
         (let ((f (brain-father brain)))
           (setf (father-state-present f) (not (father-state-present f)))
           (format t "  FATHER INTERFACE: ~:[DISCONNECTED~;CONNECTED~]~%"
                   (father-state-present f))))
        ((string= line "SPAWN")
         (env-spawn-object! (brain-env brain)
                            (format nil "OBJ_~4,'0d" (random 9999))
                            :sphere
                            (vector (randf -2.0d0 2.0d0) 1.0d0 (randf 0.5d0 3.0d0))
                            (vector (randf) (randf) (randf)))
         (format t "  Object spawned in environment. OK~%"))
        ((string= line "DA")
         (neuro-release! (brain-neuro brain) +da+  0.3d0 "manual" (brain-sim-ms brain))
         (format t "  INJECT: DOPAMINE +0.300. OK~%"))
        ((string= line "5HT")
         (neuro-release! (brain-neuro brain) +5ht+ 0.3d0 "manual" (brain-sim-ms brain))
         (format t "  INJECT: SEROTONIN +0.300. OK~%"))
        ((string= line "CORT")
         (neuro-release! (brain-neuro brain) +crt+ 0.3d0 "manual" (brain-sim-ms brain))
         (format t "  INJECT: CORTISOL +0.300. OK~%"))
        ((string= line "OT")
         (neuro-release! (brain-neuro brain) +ot+  0.3d0 "manual" (brain-sim-ms brain))
         (format t "  INJECT: OXYTOCIN +0.300. OK~%"))
        ((string= line "NE")
         (neuro-release! (brain-neuro brain) +ne+  0.3d0 "manual" (brain-sim-ms brain))
         (format t "  INJECT: NOREPINEPHRINE +0.300. OK~%"))
        ((string= line "ACH")
         (neuro-release! (brain-neuro brain) +ach+ 0.3d0 "manual" (brain-sim-ms brain))
         (format t "  INJECT: ACETYLCHOLINE +0.300. OK~%"))
        ((string-starts-with "SPEED " line)
         (let ((v (parse-double (subseq line 6))))
           (if v
               (progn (setf (brain-speed brain) v)
                      (format t "  TIME SCALE SET: ~,1fx. OK~%" v))
               (format t "  ERROR: Invalid value. Usage: SPEED <N>~%"))))
        (t (format t "  BAD COMMAND OR FILE NAME: ~a~%  Type HELP for command list.~%" line)))))))

;;; ── 22.  ENTRY POINT ─────────────────────────────────────────────────────────

(defparameter *banner*
"
  ############################################################
  #                                                          #
  #    ______  ______  ______  __   __  ______              #
  #   /\\  ___\\/\\  __ \\/\\  __ \\/\\ \"-.\\ \\/\\  ___\\             #
  #   \\ \\ \\___\\ \\  __ \\ \\ \\/\\ \\ \\ \\-.  \\ \\  __\\             #
  #    \\ \\_____\\ \\_\\ \\_\\ \\_____\\ \\_\\\\\"\\_\\ \\_____\\            #
  #     \\/_____/\\/_/\\/_/\\/_____/\\/_/ \\/_/\\/_____/            #
  #                                                          #
  #   COGNITIVE ARCHITECTURE FOR INTEGRATED NEURAL EXP.     #
  #   COPYRIGHT (C) 1994  CAINE & ABEL CORPORATION          #
  #   ALL RIGHTS RESERVED  --  UNAUTHORIZED ACCESS          #
  #   TO THIS SYSTEM IS A VIOLATION OF FEDERAL LAW          #
  #                                                          #
  #              *** SYSTEM BOOT SEQUENCE ***                #
  #                                                          #
  ############################################################
")

(defun boot-msg (label status)
  (let* ((dots (make-string (max 1 (- 48 (length label))) :initial-element #\.))
         (tag  (ecase status
                 (:ok   "[ OK ]")
                 (:fail "[FAIL]")
                 (:wait "[WAIT]"))))
    (format t "  ~a~a~a~%" label dots tag)))

(defun main (&key (frame-ms 20.0) (ws-port +ws-port+) (interactive t))
  "Boot CAINE: build the brain, start the WebSocket server and the simulation
   thread.  With :INTERACTIVE T (default) run the terminal command loop; with
   :INTERACTIVE NIL run headless (as a daemon behind the Mission Control UI),
   blocking until the brain is stopped."
  (setf *random-state* (make-random-state t))

  (format t "~a~%" *banner*)
  (format t "  C:\\CAINE\\SYSTEM> AUTOEXEC.BAT~%~%")

  (boot-msg "Loading CAINE.SYS kernel module"      :ok)
  (boot-msg "Initializing random number generator" :ok)
  (boot-msg "Allocating neural heap memory"        :ok)

  (format t "~%  C:\\CAINE\\NEURAL> BUILD_SUBSTRATE.EXE~%~%")
  (setf *brain* (make-brain))
  (boot-msg (format nil "Cortical populations (~d regions)"
                    (hash-table-count (brain-cortex *brain*)))  :ok)
  (boot-msg "Hodgkin-Huxley neuron arrays"         :ok)
  (boot-msg "STDP synapse weight tables"           :ok)
  (boot-msg "Neurochemical diffusion buffers"      :ok)
  (boot-msg "Episodic memory ring buffer (512)"    :ok)
  (boot-msg "Limbic / motor / avatar subsystems"   :ok)

  (setf (brain-running *brain*) t)

  (format t "~%  C:\\CAINE\\NET> WSSERVER.EXE /PORT:~d~%~%" ws-port)
  (let ((ok (start-ws-server *brain* ws-port)))
    (boot-msg (format nil "WebSocket server ws://localhost:~d" ws-port)
              (if ok :ok :fail)))

  (format t "~%  C:\\CAINE\\SIM> START_BRAIN.EXE /TICK:~,1fMS~%~%" frame-ms)
  (bt:make-thread (lambda () (brain-run-loop *brain* frame-ms))
                  :name "caine-brain")
  (boot-msg "Brain simulation thread"              :ok)

  (format t "~%")
  (format t "  +----------------------------------------------------------+~%")
  (format t "  |  CAINE NEURAL OPERATING SYSTEM  v1.0.0  READY           |~%")
  (format t "  |  ~52a|~%" (format nil "Mission Control --> ws://localhost:~d" ws-port))
  (format t "  +----------------------------------------------------------+~%")
  (format t "~%")

  (if interactive
      (terminal-loop *brain*)
      (progn
        (format t "  Running headless. Mission Control can connect now.~%~%")
        (loop while (brain-running *brain*) do (sleep 0.5))))

  (setf (brain-running *brain*) nil)
  (sleep 0.3)
  (format t "~%  C:\\CAINE> SHUTDOWN.EXE~%")
  (format t "  Flushing neural state to disk...~%")
  (format t "  CAINE.SYS unloaded. Goodbye.~%"))

;;; ── EOF ───────────────────────────────────────────────────────────────────────
;;;
;;;  sbcl --load caine.lisp --eval "(caine:main)"
