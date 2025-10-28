package graph

import (
    "errors"
    "math"

    "gonum.org/v1/gonum/mat"
)

// EdgeKey identifies a directed edge in the graph.
type EdgeKey struct {
    From int
    To   int
}

// Edge represents a directed edge with multi-dimensional weight, task color,
// and a freeze flag indicating the weight is not trainable.
type Edge struct {
    Weight    *mat.Dense // m x 1 weight vector
    Frozen    bool       // true: weight is frozen during training
    TaskColor string     // task color (label)
    RegCoef   float64    // L2 regularization coefficient
}

// Graph models memory as state vertices connected by directed edges.
type Graph struct {
    Vertices map[int]*mat.Dense // id -> d x 1 state vector
    Edges    map[EdgeKey]*Edge  // set of edges
    d        int                // vertex dimensionality
    m        int                // edge weight dimensionality
}

// New constructs a new memory graph with vertex dim d and edge weight dim m.
func New(d, m int) *Graph {
    return &Graph{
        Vertices: make(map[int]*mat.Dense),
        Edges:    make(map[EdgeKey]*Edge),
        d:        d,
        m:        m,
    }
}

// D returns the vertex dimensionality.
func (g *Graph) D() int { return g.d }

// M returns the edge weight dimensionality.
func (g *Graph) M() int { return g.m }

// AddVertex adds a vertex by id with a d-dimensional state vector.
func (g *Graph) AddVertex(id int, vec []float64) error {
    if len(vec) != g.d {
        return errors.New("AddVertex: vec size != d")
    }
    g.Vertices[id] = mat.NewDense(g.d, 1, vec)
    return nil
}

// GetVertex returns the vertex by id.
func (g *Graph) GetVertex(id int) *mat.Dense { return g.Vertices[id] }

// AddEdge adds a directed edge with a task color and L2 regularization.
func (g *Graph) AddEdge(from, to int, weight []float64, taskColor string, regCoef float64) error {
    if len(weight) != g.m {
        return errors.New("AddEdge: weight size != m")
    }
    ek := EdgeKey{From: from, To: to}
    g.Edges[ek] = &Edge{
        Weight:    mat.NewDense(g.m, 1, weight),
        Frozen:    false,
        TaskColor: taskColor,
        RegCoef:   regCoef,
    }
    return nil
}

// GetEdge returns an edge by endpoints.
func (g *Graph) GetEdge(from, to int) *Edge { return g.Edges[EdgeKey{From: from, To: to}] }

// FreezeEdgesByColor sets Frozen=true for all edges of the specified task color.
func (g *Graph) FreezeEdgesByColor(color string) {
    for _, e := range g.Edges {
        if e.TaskColor == color {
            e.Frozen = true
        }
    }
}

// EdgeCost returns the scalar edge cost as ||w||_2 + reg*||w||_2^2.
func EdgeCost(e *Edge) float64 {
    // ||w||_2
    r, _ := e.Weight.Dims()
    var sum float64
    for i := 0; i < r; i++ {
        v := e.Weight.At(i, 0)
        sum += v * v
    }
    norm := math.Sqrt(sum)
    return norm + e.RegCoef*sum
}

// Path describes a route as a sequence of edges and its total cost.
type Path struct {
    Edges []EdgeKey
    Cost  float64
}

// ShortestPathBellmanFord finds the shortest path from start to end filtered by
// task color. Supports arbitrary (including negative) edge weights. Path cost is
// the sum of edge costs.
func (g *Graph) ShortestPathBellmanFord(start, end int, allowedColor string) *Path {
    // Build a compact index over vertex ids (assumes arbitrary ids).
    index := make(map[int]int)
    rev := make([]int, 0, len(g.Vertices))
    i := 0
    for vid := range g.Vertices {
        index[vid] = i
        rev = append(rev, vid)
        i++
    }
    n := len(rev)
    if n == 0 {
        return nil
    }
    // Initialize distances
    dist := make([]float64, n)
    prev := make([]EdgeKey, n)
    inited := make([]bool, n)
    for k := 0; k < n; k++ {
        dist[k] = math.Inf(1)
    }
    sidx, okS := index[start]
    eidx, okE := index[end]
    if !okS || !okE {
        return nil
    }
    dist[sidx] = 0
    inited[sidx] = true

    // Collect edges of the given color
    typedEdges := make([]struct {
        from int
        to   int
        key  EdgeKey
        cost float64
    }, 0, len(g.Edges))
    for k, e := range g.Edges {
        if allowedColor != "" && e.TaskColor != allowedColor {
            continue
        }
        typedEdges = append(typedEdges, struct {
            from int
            to   int
            key  EdgeKey
            cost float64
        }{from: index[k.From], to: index[k.To], key: k, cost: EdgeCost(e)})
    }

    // Relax edges
    for it := 0; it < n-1; it++ {
        changed := false
        for _, te := range typedEdges {
            if dist[te.from]+te.cost < dist[te.to] {
                dist[te.to] = dist[te.from] + te.cost
                prev[te.to] = te.key
                inited[te.to] = true
                changed = true
            }
        }
        if !changed {
            break
        }
    }
    // Check for negative cycles
    for _, te := range typedEdges {
        if dist[te.from]+te.cost < dist[te.to] {
            // Negative cycle detected — return nil for stability
            return nil
        }
    }

    if math.IsInf(dist[eidx], 1) || !inited[eidx] {
        return nil
    }
    // Reconstruct path
    path := make([]EdgeKey, 0)
    cur := eidx
    for cur != sidx {
        ek := prev[cur]
        path = append(path, ek)
        cur = index[ek.From]
    }
    // Reverse
    for i := 0; i < len(path)/2; i++ {
        j := len(path) - 1 - i
        path[i], path[j] = path[j], path[i]
    }
    // Total cost
    var total float64
    for _, ek := range path {
        total += EdgeCost(g.Edges[ek])
    }
    return &Path{Edges: path, Cost: total}
}

// AttentionWeight computes softmin attention: exp(-beta * cost).
func AttentionWeight(pathCost, beta float64) float64 {
    return math.Exp(-beta * pathCost)
}

// clamp01 clamps a value to [0,1].
func clamp01(v float64) float64 {
    if v < 0 {
        return 0
    }
    if v > 1 {
        return 1
    }
    return v
}

// ShortestPathWithInput is a Bellman–Ford variant where edge cost depends on
// the input x via gate(e, x) in [0,1]. Larger gate makes the edge more
// preferable. Final edge cost: base_cost + gamma * (1 - gate). Filtering by
// task color is preserved.
func (g *Graph) ShortestPathWithInput(start, end int, allowedColor string, x []float64, gate func(e *Edge, x []float64) float64, gamma float64) *Path {
    // Build vertex indices
    index := make(map[int]int)
    rev := make([]int, 0, len(g.Vertices))
    i := 0
    for vid := range g.Vertices {
        index[vid] = i
        rev = append(rev, vid)
        i++
    }
    n := len(rev)
    if n == 0 {
        return nil
    }
    // Initialize distances
    dist := make([]float64, n)
    prev := make([]EdgeKey, n)
    inited := make([]bool, n)
    for k := 0; k < n; k++ {
        dist[k] = math.Inf(1)
    }
    sidx, okS := index[start]
    eidx, okE := index[end]
    if !okS || !okE {
        return nil
    }
    dist[sidx] = 0
    inited[sidx] = true

    // Prepare edges with color filtering and input-dependent penalty
    typedEdges := make([]struct {
        from int
        to   int
        key  EdgeKey
        cost float64
    }, 0, len(g.Edges))
    for k, e := range g.Edges {
        if allowedColor != "" && e.TaskColor != allowedColor {
            continue
        }
        base := EdgeCost(e)
        var penalty float64
        if gate != nil {
            gval := clamp01(gate(e, x))
            penalty = gamma * (1 - gval)
        }
        typedEdges = append(typedEdges, struct {
            from int
            to   int
            key  EdgeKey
            cost float64
        }{from: index[k.From], to: index[k.To], key: k, cost: base + penalty})
    }

    // Relax edges
    for it := 0; it < n-1; it++ {
        changed := false
        for _, te := range typedEdges {
            if dist[te.from]+te.cost < dist[te.to] {
                dist[te.to] = dist[te.from] + te.cost
                prev[te.to] = te.key
                inited[te.to] = true
                changed = true
            }
        }
        if !changed {
            break
        }
    }
    // Check negative cycles
    for _, te := range typedEdges {
        if dist[te.from]+te.cost < dist[te.to] {
            return nil
        }
    }

    if math.IsInf(dist[eidx], 1) || !inited[eidx] {
        return nil
    }
    // Reconstruct path
    path := make([]EdgeKey, 0)
    cur := eidx
    for cur != sidx {
        ek := prev[cur]
        path = append(path, ek)
        cur = index[ek.From]
    }
    for i := 0; i < len(path)/2; i++ {
        j := len(path) - 1 - i
        path[i], path[j] = path[j], path[i]
    }
    var total float64
    for _, ek := range path {
        // Recompute final cost with gate for reporting
        e := g.Edges[ek]
        base := EdgeCost(e)
        var penalty float64
        if gate != nil {
            penalty = gamma * (1 - clamp01(gate(e, x)))
        }
        total += base + penalty
    }
    return &Path{Edges: path, Cost: total}
}