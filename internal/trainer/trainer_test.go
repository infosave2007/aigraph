package trainer

import (
    "testing"

    "gonum.org/v1/gonum/mat"
    "neirograph/internal/dataset"
    "neirograph/internal/graph"
)

// TestNoForgetting ensures accuracy on the first task does not drop after
// sequentially training subsequent tasks.
func TestNoForgetting(t *testing.T) {
    d := 2
    m := d + 1
    g := graph.New(d, m)
    _ = g.AddVertex(0, []float64{0, 0})
    tr := NewTrainer(g, 0, 0.1)

    cats := dataset.NewLinearTask("cats", "red", d, 500, 42, []float64{1.2, -0.6}, 0.1, 0.02)
    dogs := dataset.NewLinearTask("dogs", "blue", d, 500, 43, []float64{-0.8, 1.0}, -0.2, 0.02)
    birds := dataset.NewLinearTask("birds", "green", d, 500, 44, []float64{0.5, 0.3}, 0.0, 0.02)

    // Accuracy after training the first task
    _, accCatsTrain := tr.TrainTaskPerceptron(cats)
    accCats1, _, _ := tr.Accuracy(cats)

    // Sequentially train other tasks
    tr.TrainTaskPerceptron(dogs)
    tr.TrainTaskPerceptron(birds)

    accCats2, _, _ := tr.Accuracy(cats)

    if accCats2 < accCats1-1e-6 {
        t.Fatalf("accuracy dropped: before=%.3f after=%.3f (train=%.3f)", accCats1, accCats2, accCatsTrain)
    }
}

// TestRoutingWithInput verifies that input-dependent routing changes the chosen path.
func TestRoutingWithInput(t *testing.T) {
    d := 2
    m := d + 1
    g := graph.New(d, m)
    _ = g.AddVertex(0, []float64{0, 0})
    _ = g.AddVertex(1, []float64{0.5, 0})
    _ = g.AddVertex(2, []float64{-0.5, 0})
    _ = g.AddVertex(3, []float64{0, 1})
    // Two alternative paths (red): 0->1->3 and 0->2->3.
    // Weights are set so xA prefers via 1 and xB via 2.
    _ = g.AddEdge(0, 1, []float64{2.0, 0.0, -0.1}, "red", 1e-4)
    _ = g.AddEdge(1, 3, []float64{1.0, 0.0, 0.0}, "red", 1e-4)
    // Strengthen bias on the alternative path to make xA attention reliably higher
    _ = g.AddEdge(0, 2, []float64{-2.0, 0.0, 1.0}, "red", 1e-4)
    _ = g.AddEdge(2, 3, []float64{-1.0, 0.0, 0.0}, "red", 1e-4)
    tr := NewTrainer(g, 0, 0.1)

    xA := []float64{+1.0, 0.0}
    xB := []float64{-1.0, 0.0}
    gate := func(e *graph.Edge, x []float64) float64 { return tr.GateEdge(e, x) }
    pA := g.ShortestPathWithInput(0, 3, "red", xA, gate, 1.0)
    pB := g.ShortestPathWithInput(0, 3, "red", xB, gate, 1.0)
    if pA == nil || pB == nil {
        t.Fatalf("paths not found")
    }
    // First step must differ: (0->1) vs (0->2)
    if len(pA.Edges) == 0 || len(pB.Edges) == 0 {
        t.Fatalf("empty paths")
    }
    if !(pA.Edges[0].To == 1 && pB.Edges[0].To == 2) {
        t.Fatalf("unexpected first edges: pA=%v pB=%v", pA.Edges[0], pB.Edges[0])
    }
}

// TestAttentionWithInput checks attention is higher for input aligned with the path.
func TestAttentionWithInput(t *testing.T) {
    d := 2
    m := d + 1
    g := graph.New(d, m)
    _ = g.AddVertex(0, []float64{0, 0})
    _ = g.AddVertex(1, []float64{0.5, 0})
    _ = g.AddVertex(2, []float64{-0.5, 0})
    _ = g.AddVertex(3, []float64{0, 1})
    _ = g.AddEdge(0, 1, []float64{2.0, 0.0, -0.1}, "red", 1e-4)
    _ = g.AddEdge(1, 3, []float64{1.0, 0.0, 0.0}, "red", 1e-4)
    _ = g.AddEdge(0, 2, []float64{-2.0, 0.0, 0.1}, "red", 1e-4)
    _ = g.AddEdge(2, 3, []float64{-1.0, 0.0, 0.0}, "red", 1e-4)
    tr := NewTrainer(g, 0, 0.5)
    xA := []float64{+1.0, 0.0}
    xB := []float64{-1.0, 0.0}
    aA, okA := tr.AttentionWithInput("red", xA)
    aB, okB := tr.AttentionWithInput("red", xB)
    if !okA || !okB {
        t.Fatalf("attention not computed")
    }
    if aA <= aB {
        t.Fatalf("expected higher attention for xA, got aA=%.4f aB=%.4f", aA, aB)
    }
}

// TestSharedLayerPhi проверяет, что общий слой признаков влияет на гейт
func TestSharedLayerPhi(t *testing.T) {
    d := 2
    m := d + 1
    g := graph.New(d, m)
    _ = g.AddVertex(0, []float64{0, 0})
    _ = g.AddVertex(1, []float64{0, 1})
    _ = g.AddEdge(0, 1, []float64{1.0, 0.0, 0.0}, "red", 1e-4)
    tr := NewTrainer(g, 0, 0.1)
    // настроим WShared = [[2,0],[0,1]]
    w := mat.NewDense(d, d, []float64{2, 0, 0, 1})
    tr.WShared = w
    tr.UseShared = true
    x := []float64{0.5, 0.0}
    // без shared гейт = sigmoid(dot([1,0],[0.5,0]) = sigmoid(0.5)
    tr.UseShared = false
    g0 := tr.GateEdge(g.GetEdge(0, 1), x)
    tr.UseShared = true
    g1 := tr.GateEdge(g.GetEdge(0, 1), x) // dot([1,0],[phi(x)=[1.0,0]]) => sigmoid(1.0)
    if !(g1 > g0) {
        t.Fatalf("expected gate to increase with shared projection, got g0=%.4f g1=%.4f", g0, g1)
    }
}

// TestUCILoaderSanity loads local banknote dataset and checks dimensions/non-empty.
func TestUCILoaderSanity(t *testing.T) {
    ds, err := dataset.LoadUCI("banknote", "../data")
    if err != nil {
        t.Fatalf("LoadUCI failed: %v", err)
    }
    if ds.Dim != 4 {
        t.Fatalf("unexpected dim: %d", ds.Dim)
    }
    if len(ds.Data) == 0 {
        t.Fatalf("empty dataset")
    }
}