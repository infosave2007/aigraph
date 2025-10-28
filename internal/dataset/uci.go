package dataset

import (
    "bufio"
    "errors"
    "os"
    "path/filepath"
    "strconv"
    "strings"
)

// LoadUCI loads a small public binary dataset from local CSV.
// Supported name: "banknote" (file: data/banknote.csv).
// Format: no header; last value is label {0,1}; features are float64.
func LoadUCI(name string, color string) (DataSet, error) {
    var fn string
    switch name {
    case "banknote":
        fn = filepath.Join("data", "banknote.csv")
    default:
        return DataSet{}, errors.New("unsupported UCI dataset")
    }
    // Try open from current and parent directories
    f, err := os.Open(fn)
    if err != nil {
        alt := filepath.Join("..", fn)
        f2, err2 := os.Open(alt)
        if err2 != nil {
            alt2 := filepath.Join("..", "..", fn)
            f3, err3 := os.Open(alt2)
            if err3 != nil {
                return DataSet{}, err
            }
            f = f3
        } else {
            f = f2
        }
    }
    defer f.Close()
    var rows [][]float64
    var labels []int
    sc := bufio.NewScanner(f)
    for sc.Scan() {
        line := strings.TrimSpace(sc.Text())
        if line == "" { continue }
        parts := strings.Split(line, ",")
        if len(parts) < 2 {
            continue
        }
        vals := make([]float64, 0, len(parts)-1)
        for i := 0; i < len(parts)-1; i++ {
            v, err := strconv.ParseFloat(strings.TrimSpace(parts[i]), 64)
            if err != nil { return DataSet{}, err }
            vals = append(vals, v)
        }
        ystr := strings.TrimSpace(parts[len(parts)-1])
        y := -1
        if ystr == "1" { y = +1 } else { y = -1 }
        rows = append(rows, vals)
        labels = append(labels, y)
    }
    if err := sc.Err(); err != nil {
        return DataSet{}, err
    }
    if len(rows) == 0 { return DataSet{}, errors.New("empty dataset") }

    dim := len(rows[0])
    // Feature standardization: (x - mean) / std
    means := make([]float64, dim)
    for _, r := range rows {
        for i := 0; i < dim; i++ { means[i] += r[i] }
    }
    for i := 0; i < dim; i++ { means[i] /= float64(len(rows)) }
    stds := make([]float64, dim)
    for _, r := range rows {
        for i := 0; i < dim; i++ {
            d := r[i] - means[i]
            stds[i] += d * d
        }
    }
    for i := 0; i < dim; i++ {
        stds[i] = mathSqrtSafe(stds[i] / float64(len(rows)))
        if stds[i] == 0 { stds[i] = 1 }
    }
    samples := make([]Sample, 0, len(rows))
    for idx, r := range rows {
        x := make([]float64, dim)
        for i := 0; i < dim; i++ {
            x[i] = (r[i] - means[i]) / stds[i]
        }
        samples = append(samples, Sample{X: x, Y: labels[idx]})
    }
    return DataSet{Dim: dim, Data: samples, Name: name, Color: color}, nil
}

func mathSqrtSafe(v float64) float64 {
    if v < 0 { return 0 }
    // Simple wrapper to avoid importing math; Newton's method for sqrt
    if v == 0 { return 0 }
    z := v
    for i := 0; i < 10; i++ {
        z = 0.5 * (z + v/z)
    }
    return z
}