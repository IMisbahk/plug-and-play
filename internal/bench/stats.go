package bench

import (
	"math"
	"sort"
	"time"

	hdr "github.com/HdrHistogram/hdrhistogram-go"
)

// Dist is a millisecond latency distribution backed by an HDR histogram.
type Dist struct {
	Count  int     `json:"count"`
	MinMS  float64 `json:"min_ms"`
	MeanMS float64 `json:"mean_ms"`
	P50MS  float64 `json:"p50_ms"`
	P95MS  float64 `json:"p95_ms"`
	P99MS  float64 `json:"p99_ms"`
	MaxMS  float64 `json:"max_ms"`
}

// Percentiles exposes the conventional p50/p95/p99 view.
func (d Dist) Percentiles() (p50, p95, p99 float64) {
	return d.P50MS, d.P95MS, d.P99MS
}

// buildDist records millisecond values in microsecond precision so small TTFT
// differences survive HDR quantization.
func buildDist(values []float64) Dist {
	if len(values) == 0 {
		return Dist{}
	}
	cp := make([]float64, len(values))
	copy(cp, values)
	sort.Float64s(cp)
	h := hdr.New(1, int64(24*time.Hour/time.Microsecond), 3)
	for _, v := range cp {
		if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
			continue
		}
		us := int64(math.Round(v * 1000))
		if us < 1 {
			us = 1
		}
		// Exclude absurd outliers rather than failing a benchmark report.
		if us > int64(24*time.Hour/time.Microsecond) {
			us = int64(24 * time.Hour / time.Microsecond)
		}
		_ = h.RecordValue(us)
	}
	if h.TotalCount() == 0 {
		return Dist{}
	}
	return Dist{
		Count:  int(h.TotalCount()),
		MinMS:  float64(h.Min()) / 1000,
		MeanMS: h.Mean() / 1000,
		P50MS:  float64(h.ValueAtQuantile(50)) / 1000,
		P95MS:  float64(h.ValueAtQuantile(95)) / 1000,
		P99MS:  float64(h.ValueAtQuantile(99)) / 1000,
		MaxMS:  float64(h.Max()) / 1000,
	}
}
