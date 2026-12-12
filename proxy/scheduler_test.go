package main

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestPriorityScore_FormulaAndAging(t *testing.T) {
	if got := priorityScore(0, false, 0, 25.0); got != 0 {
		t.Fatalf("turn 0 cold expected 0, got %v", got)
	}
	if got := priorityScore(1, false, 0, 25.0); got != 100 {
		t.Fatalf("turn 1 cold expected 100, got %v", got)
	}
	if got := priorityScore(1, true, 0, 25.0); got != 150 {
		t.Fatalf("turn 1 warm expected 150, got %v", got)
	}
	// Anti-starvation: Turn 0 waiting 7s at 25/s = 175 > fresh warm Turn 1 (150).
	agedTurn0 := priorityScore(0, false, 7*time.Second, 25.0)
	warmTurn1 := priorityScore(1, true, 0, 25.0)
	if agedTurn0 <= warmTurn1 {
		t.Fatalf("expected 7s-aged turn 0 (%v) to beat fresh warm turn 1 (%v)", agedTurn0, warmTurn1)
	}
	// Negative duration (clock skew) must be clamped to 0.
	if got := priorityScore(0, false, -5*time.Second, 25.0); got != 0 {
		t.Fatalf("negative waited duration must clamp to 0, got %v", got)
	}
}

func TestScheduler_ContinuumPriorityAndAging(t *testing.T) {
	fakeNow := time.Date(2026, 12, 12, 12, 0, 0, 0, time.UTC)
	var clockMu sync.Mutex
	getNow := func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return fakeNow
	}
	advance := func(d time.Duration) {
		clockMu.Lock()
		fakeNow = fakeNow.Add(d)
		clockMu.Unlock()
	}

	s := NewScheduler(SchedulerConfig{
		MaxInFlight: 1,
		MaxQueue:    10,
		SessionTTL:  30 * time.Second,
		AgingPerSec: 25.0,
	})
	s.nowFunc = getNow

	// Warm up sess_A by completing Turn 0.
	relWarm, _, err := s.Acquire(context.Background(), "sess_A", 0)
	if err != nil {
		t.Fatalf("warmup acquire failed: %v", err)
	}
	relWarm()

	// Occupy the single GPU slot with a blocker.
	relBlocker, _, err := s.Acquire(context.Background(), "blocker", 0)
	if err != nil {
		t.Fatalf("blocker acquire failed: %v", err)
	}

	// Enqueue 3 waiters in reverse priority order:
	//   1) sess_B Turn 0 (cold = 0)
	//   2) sess_C Turn 1 (cold = 100)
	//   3) sess_A Turn 1 (warm = 150)
	type reqSpec struct {
		name string
		sess string
		turn int
	}
	specs := []reqSpec{
		{"B_t0_cold", "sess_B", 0},
		{"C_t1_cold", "sess_C", 1},
		{"A_t1_warm", "sess_A", 1},
	}

	orderCh := make(chan string, 3)
	for i, sp := range specs {
		go func(sp reqSpec) {
			rel, _, err := s.Acquire(context.Background(), sp.sess, sp.turn)
			if err != nil {
				t.Errorf("%s acquire failed: %v", sp.name, err)
				return
			}
			orderCh <- sp.name
			rel()
		}(sp)
		// Wait until this goroutine is visibly queued so insertion order is deterministic.
		for s.Stats().Queued < i+1 {
			time.Sleep(time.Millisecond)
		}
	}

	// Release blocker -> Continuum priority must run A_t1_warm -> C_t1_cold -> B_t0_cold.
	relBlocker()

	want := []string{"A_t1_warm", "C_t1_cold", "B_t0_cold"}
	for i, w := range want {
		got := <-orderCh
		if got != w {
			t.Fatalf("dispatch #%d: got %s, want %s", i+1, got, w)
		}
	}

	// --- Anti-starvation aging test ---
	relBlocker2, _, _ := s.Acquire(context.Background(), "blocker2", 0)

	ageCh := make(chan string, 2)
	go func() {
		rel, _, _ := s.Acquire(context.Background(), "sess_old_t0", 0)
		ageCh <- "old_t0"
		rel()
	}()
	for s.Stats().Queued < 1 {
		time.Sleep(time.Millisecond)
	}

	// Advance fake clock 7 seconds: old_t0 now has score 175 > fresh warm sess_A Turn 1 (150).
	advance(7 * time.Second)

	go func() {
		rel, _, _ := s.Acquire(context.Background(), "sess_A", 1)
		ageCh <- "fresh_warm_t1"
		rel()
	}()
	for s.Stats().Queued < 2 {
		time.Sleep(time.Millisecond)
	}

	relBlocker2()

	first := <-ageCh
	second := <-ageCh
	if first != "old_t0" || second != "fresh_warm_t1" {
		t.Fatalf("aging failed: expected [old_t0, fresh_warm_t1], got [%s, %s]", first, second)
	}
}

func TestScheduler_FIFOToggle(t *testing.T) {
	s := NewScheduler(SchedulerConfig{
		MaxInFlight:     1,
		MaxQueue:        4,
		DisablePriority: true,
	})
	relBlocker, _, _ := s.Acquire(context.Background(), "blocker", 0)

	orderCh := make(chan string, 2)
	go func() {
		rel, _, _ := s.Acquire(context.Background(), "s1", 0)
		orderCh <- "first_t0"
		rel()
	}()
	for s.Stats().Queued < 1 {
		time.Sleep(time.Millisecond)
	}
	go func() {
		rel, _, _ := s.Acquire(context.Background(), "s2", 2)
		orderCh <- "second_t2"
		rel()
	}()
	for s.Stats().Queued < 2 {
		time.Sleep(time.Millisecond)
	}

	relBlocker()
	if got := <-orderCh; got != "first_t0" {
		t.Fatalf("FIFO mode should admit first_t0 before second_t2, got %s", got)
	}
	<-orderCh
}

func TestScheduler_Backpressure429AndBoundedMemory(t *testing.T) {
	s := NewScheduler(SchedulerConfig{
		MaxInFlight:        1,
		MaxQueue:           1,
		SessionTTL:         30 * time.Second,
		MaxTrackedSessions: 3,
	})

	rel1, _, err := s.Acquire(context.Background(), "s1", 0)
	if err != nil {
		t.Fatalf("slot 1 failed: %v", err)
	}

	done2 := make(chan struct{})
	go func() {
		rel2, _, err := s.Acquire(context.Background(), "s2", 0)
		if err == nil {
			rel2()
		}
		close(done2)
	}()
	for s.Stats().Queued < 1 {
		time.Sleep(time.Millisecond)
	}

	// Queue is now full (MaxQueue=1): 3rd request MUST fail immediately with ErrQueueFull.
	_, _, err3 := s.Acquire(context.Background(), "s3", 0)
	if !errors.Is(err3, ErrQueueFull) {
		t.Fatalf("expected ErrQueueFull, got %v", err3)
	}
	if st := s.Stats(); st.Rejected429 != 1 {
		t.Fatalf("expected Rejected429=1, got %d", st.Rejected429)
	}

	rel1()
	<-done2

	// Complete 8 unique sessions and confirm sessionLastSeen never exceeds MaxTrackedSessions=3.
	for i := 0; i < 8; i++ {
		rel, _, err := s.Acquire(context.Background(), "uniq_"+string(rune('a'+i)), 0)
		if err != nil {
			t.Fatalf("acquire %d failed: %v", i, err)
		}
		rel()
	}
	if st := s.Stats(); st.ActiveSessions > 3 {
		t.Fatalf("session map grew past MaxTrackedSessions=3: got %d", st.ActiveSessions)
	}
}

func TestScheduler_ContextCancelNoSlotLeak(t *testing.T) {
	s := NewScheduler(SchedulerConfig{MaxInFlight: 1, MaxQueue: 4})
	rel1, _, _ := s.Acquire(context.Background(), "holder", 0)

	ctx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	go func() {
		_, _, err := s.Acquire(ctx, "doomed", 0)
		errCh <- err
	}()
	for s.Stats().Queued < 1 {
		time.Sleep(time.Millisecond)
	}

	cancel()
	if err := <-errCh; !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}

	// Double-calling release must also be safe (sync.Once).
	rel1()
	rel1()

	if st := s.Stats(); st.InFlight != 0 || st.Queued != 0 {
		t.Fatalf("slot leaked after cancel/double-release: %+v", st)
	}
}

func TestScheduler_RaceStress(t *testing.T) {
	s := NewScheduler(SchedulerConfig{MaxInFlight: 4, MaxQueue: 32, AgingPerSec: 25.0})
	var cur atomic.Int32
	var maxSeen atomic.Int32
	var wg sync.WaitGroup

	for i := 0; i < 24; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
			defer cancel()
			rel, _, err := s.Acquire(ctx, "sess", id%3)
			if err != nil {
				return
			}
			now := cur.Add(1)
			for {
				prev := maxSeen.Load()
				if now <= prev || maxSeen.CompareAndSwap(prev, now) {
					break
				}
			}
			time.Sleep(2 * time.Millisecond)
			cur.Add(-1)
			rel()
		}(i)
	}
	wg.Wait()

	if maxSeen.Load() > 4 {
		t.Fatalf("concurrency cap violated: maxSeen=%d > 4", maxSeen.Load())
	}
	if st := s.Stats(); st.InFlight != 0 || st.Queued != 0 {
		t.Fatalf("expected clean drain, got %+v", st)
	}
}
