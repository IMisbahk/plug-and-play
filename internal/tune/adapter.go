package tune

import (
	"context"

	"github.com/IMisbahk/plug-and-play/internal/bench"
)

// MeasureWithBench adapts a streaming load benchmark. The caller restarts
// llama-server with Candidate flags before each measurement; this function
// only records the endpoint that is already serving that candidate.
func MeasureWithBench(base bench.Config) MeasureFunc {
	return func(ctx context.Context, _ Candidate) (Observation, error) {
		report, err := bench.RunLoad(ctx, base)
		return Observation{
			TTFTMS:       report.TTFT.MeanMS,
			TokensPerSec: report.ThroughputTPS,
			P50MS:        report.Latency.P50MS,
			P95MS:        report.Latency.P95MS,
			P99MS:        report.Latency.P99MS,
			Requests:     report.Requests,
			Errors:       report.Failures,
		}, err
	}
}
