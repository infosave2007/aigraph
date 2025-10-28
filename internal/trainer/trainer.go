package trainer

import (
    "math"

    "gonum.org/v1/gonum/mat"

    "neirograph/internal/dataset"
    "neirograph/internal/graph"
)

// Trainer implements a simple perceptron-based trainer that adds a color-coded
// path to the memory graph and freezes previously learned paths to avoid forgetting.
type Trainer struct {
    G        *graph.Graph
    SourceID int
    nextSink int
    Beta     float64 // attention temperature for reporting
    LR       float64 // learning rate
    Epochs   int     // number of epochs
    // Shared feature layer (frozen)
    WShared  *mat.Dense // d x d projection matrix
    UseShared bool      // whether to apply the shared feature layer
}

// NewTrainer constructs a Trainer with defaults.
func NewTrainer(g *graph.Graph, sourceID int, beta float64) *Trainer {
    return &Trainer{G: g, SourceID: sourceID, nextSink: 1, Beta: beta, LR: 0.1, Epochs: 10, UseShared: true}
}

// TrainTaskPerceptron trains a linear classifier for the given task and adds
// a new Source->Sink edge of the task's color. The edge weight is a (dim+1)
// vector, including bias. Edges of other colors are frozen to preserve prior tasks.
func (t *Trainer) TrainTaskPerceptron(ds dataset.DataSet) (sinkID int, accTrain float64) {
    dim := ds.Dim
    // Initialize shared feature layer as identity (kept frozen)
    if t.UseShared && t.WShared == nil {
        eye := mat.NewDense(dim, dim, nil)
        for i := 0; i < dim; i++ {
            for j := 0; j < dim; j++ {
                v := 0.0
                if i == j {
                    v = 1.0
                }
                eye.Set(i, j, v)
            }
        }
        t.WShared = eye
    }
    // Add sink vertex for this task
    sinkID = t.nextSink
    t.nextSink++
    // The vertex stores the task "state" (we use the mean feature vector here)
    mean := make([]float64, dim)
    cnt := 0
    for _, s := range ds.Data {
        for i := 0; i < dim; i++ {
            mean[i] += s.X[i]
        }
        cnt++
    }
    if cnt > 0 {
        for i := 0; i < dim; i++ {
            mean[i] /= float64(cnt)
        }
    }
    _ = t.G.AddVertex(sinkID, mean)

    // Initialize perceptron weight (dim + 1), last component is bias
    w := mat.NewDense(dim+1, 1, nil)
    // Zero-initialize
    for i := 0; i < dim+1; i++ {
        w.Set(i, 0, 0)
    }

    // Perceptron training
    for ep := 0; ep < t.Epochs; ep++ {
        for _, s := range ds.Data {
            // apply shared feature layer if enabled
            xPhi := t.PhiShared(s.X)
            // x' = [xPhi, 1] (bias), y in {-1, +1}
            dot := 0.0
            for i := 0; i < dim; i++ {
                dot += w.At(i, 0) * xPhi[i]
            }
            dot += w.At(dim, 0) * 1.0
            if float64(s.Y)*dot <= 0 { // misclassification
                // w <- w + lr * y * xPhi'
                for i := 0; i < dim; i++ {
                    w.Set(i, 0, w.At(i, 0)+t.LR*float64(s.Y)*xPhi[i])
                }
                w.Set(dim, 0, w.At(dim, 0)+t.LR*float64(s.Y)*1.0)
            }
        }
    }

    // Train-set evaluation
    correct := 0
    for _, s := range ds.Data {
        xPhi := t.PhiShared(s.X)
        dot := 0.0
        for i := 0; i < dim; i++ {
            dot += w.At(i, 0) * xPhi[i]
        }
        dot += w.At(dim, 0) * 1.0
        pred := -1
        if dot > 0 {
            pred = +1
        }
        if pred == s.Y {
            correct++
        }
    }
    accTrain = float64(correct) / float64(len(ds.Data))

    // Freeze all previously trained paths (edges of their colors)
    for _, e := range t.G.Edges {
        e.Frozen = true
    }

    // Add Source->sink edge with task color and L2-regularization.
    // Edge cost = ||w|| + reg*||w||^2. Negative components are allowed.
    // CLI/HTTP export uses this weight as parameters of the linear classifier.
    weight := make([]float64, dim+1)
    for i := 0; i < dim+1; i++ {
        weight[i] = w.At(i, 0)
    }
    _ = t.G.AddEdge(t.SourceID, sinkID, weight, ds.Color, 1e-4)
    return
}

// Predict for a specific task color. Applies the learned Source->sink edge;
// returns +1/-1 and a boolean flag.
func (t *Trainer) Predict(color string, x []float64) (int, bool) {
    // Find corresponding sink by color
    var sink int
    var edgeForColor *graph.Edge
    for k, e := range t.G.Edges {
        if k.From == t.SourceID && e.TaskColor == color {
            sink = k.To
            edgeForColor = e
            break
        }
    }
    if edgeForColor == nil {
        return 0, false
    }
    // Try input-dependent routing (gate)
    path := t.G.ShortestPathWithInput(
        t.SourceID,
        sink,
        color,
        x,
        func(e *graph.Edge, x []float64) float64 { return t.GateEdge(e, x) },
        1.0, // gamma: сила штрафа за низкий gate
    )
    if path != nil && len(path.Edges) > 0 {
        // Predict via the last edge of the path (linear classifier)
        last := path.Edges[len(path.Edges)-1]
        e := t.G.Edges[last]
        r, _ := e.Weight.Dims()
        dim := r - 1
        dot := 0.0
        for i := 0; i < dim; i++ {
            dot += e.Weight.At(i, 0) * x[i]
        }
        dot += e.Weight.At(dim, 0) * 1.0
        if dot > 0 {
            return +1, true
        }
        return -1, true
    }
    // Fallback: apply a single edge directly
    r, _ := edgeForColor.Weight.Dims()
    dim := r - 1
    dot := 0.0
    for i := 0; i < dim; i++ {
        dot += edgeForColor.Weight.At(i, 0) * x[i]
    }
    dot += edgeForColor.Weight.At(dim, 0) * 1.0
    if dot > 0 {
        return +1, true
    }
    return -1, true
}

// Attention for task color: exp(-beta * cost)
func (t *Trainer) Attention(color string) (float64, bool) {
    for k, e := range t.G.Edges {
        if k.From == t.SourceID && e.TaskColor == color {
            return graph.AttentionWeight(graph.EdgeCost(e), t.Beta), true
        }
    }
    return 0, false
}

// GateEdge — input-dependent edge activation in [0,1]: sigmoid(dot([w,b],[x,1]))
func (t *Trainer) GateEdge(e *graph.Edge, x []float64) float64 {
    // apply shared feature layer
    xPhi := t.PhiShared(x)
    r, _ := e.Weight.Dims()
    dim := r - 1
    dot := 0.0
    for i := 0; i < dim; i++ {
        dot += e.Weight.At(i, 0) * xPhi[i]
    }
    dot += e.Weight.At(dim, 0) * 1.0
    // sigmoid
    return 1.0 / (1.0 + math.Exp(-dot))
}

// AttentionWithInput computes attention for a color by combining path cost and
// average gate along the path.
func (t *Trainer) AttentionWithInput(color string, x []float64) (float64, bool) {
    // Find sink
    var sink int
    for k, e := range t.G.Edges {
        if k.From == t.SourceID && e.TaskColor == color {
            sink = k.To
            break
        }
    }
    if sink == 0 && t.SourceID != 0 { // not found
        return 0, false
    }
    path := t.G.ShortestPathWithInput(
        t.SourceID,
        sink,
        color,
        t.PhiShared(x),
        func(e *graph.Edge, x []float64) float64 { return t.GateEdge(e, x) },
        1.0,
    )
    if path == nil {
        return 0, false
    }
    // average gate over path edges
    if len(path.Edges) == 0 {
        return 0, false
    }
    var gateSum float64
    for _, ek := range path.Edges {
        gateSum += t.GateEdge(t.G.Edges[ek], t.PhiShared(x))
    }
    gateAvg := gateSum / float64(len(path.Edges))
    return gateAvg * graph.AttentionWeight(path.Cost, t.Beta), true
}

// PhiShared applies the shared feature layer (WShared*x) or returns x if disabled.
func (t *Trainer) PhiShared(x []float64) []float64 {
    if !t.UseShared || t.WShared == nil {
        return x
    }
    r, c := t.WShared.Dims()
    if len(x) != c {
        // dimension mismatch — return x unchanged
        return x
    }
    out := make([]float64, r)
    for i := 0; i < r; i++ {
        sum := 0.0
        for j := 0; j < c; j++ {
            sum += t.WShared.At(i, j) * x[j]
        }
        out[i] = sum
    }
    return out
}

// Accuracy computes accuracy for the given task dataset.
func (t *Trainer) Accuracy(ds dataset.DataSet) (float64, int, int) {
    correct := 0
    for _, s := range ds.Data {
        pred, ok := t.Predict(ds.Color, s.X)
        if !ok {
            continue
        }
        if pred == s.Y {
            correct++
        }
    }
    return float64(correct) / float64(len(ds.Data)), correct, len(ds.Data)
}

// CompareAcc computes per-task accuracies across a list of datasets.
func (t *Trainer) CompareAcc(tasks []dataset.DataSet) map[string]float64 {
    out := make(map[string]float64)
    for _, ds := range tasks {
        acc, _, _ := t.Accuracy(ds)
        out[ds.Name] = acc
    }
    return out
}

// Norm returns the L2-norm of the edge weight for the specified color.
func (t *Trainer) Norm(color string) (float64, bool) {
    for k, e := range t.G.Edges {
        if k.From == t.SourceID && e.TaskColor == color {
            r, _ := e.Weight.Dims()
            sum := 0.0
            for i := 0; i < r; i++ {
                v := e.Weight.At(i, 0)
                sum += v * v
            }
            return math.Sqrt(sum), true
        }
    }
    return 0, false
}