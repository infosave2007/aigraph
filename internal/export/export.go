package export

import (
    "encoding/json"
    "os"

    "neirograph/internal/graph"
)

// ModelExport serializes the graph and edges for publishing.
type ModelExport struct {
    D      int                 `json:"d"`
    M      int                 `json:"m"`
    Nodes  map[int][]float64   `json:"nodes"`
    Edges  []ExportedEdge      `json:"edges"`
    Beta   float64             `json:"beta"`
    Shared *SharedConfig       `json:"shared,omitempty"`
}

type ExportedEdge struct {
    From      int       `json:"from"`
    To        int       `json:"to"`
    Weight    []float64 `json:"weight"`
    Frozen    bool      `json:"frozen"`
    TaskColor string    `json:"taskColor"`
    RegCoef   float64   `json:"regCoef"`
    Cost      float64   `json:"cost"`
    Attention float64   `json:"attention"`
}

type SharedConfig struct {
    Enabled bool        `json:"enabled"`
    Matrix  [][]float64 `json:"matrix,omitempty"`
}

// Build constructs the export structure from the graph.
func Build(g *graph.Graph, beta float64) ModelExport {
    nodes := make(map[int][]float64)
    for id, v := range g.Vertices {
        r, _ := v.Dims()
        tmp := make([]float64, r)
        for i := 0; i < r; i++ {
            tmp[i] = v.At(i, 0)
        }
        nodes[id] = tmp
    }
    edges := make([]ExportedEdge, 0, len(g.Edges))
    for k, e := range g.Edges {
        r, _ := e.Weight.Dims()
        w := make([]float64, r)
        for i := 0; i < r; i++ {
            w[i] = e.Weight.At(i, 0)
        }
        cost := graph.EdgeCost(e)
        edges = append(edges, ExportedEdge{
            From:      k.From,
            To:        k.To,
            Weight:    w,
            Frozen:    e.Frozen,
            TaskColor: e.TaskColor,
            RegCoef:   e.RegCoef,
            Cost:      cost,
            Attention: graph.AttentionWeight(cost, beta),
        })
    }
    return ModelExport{D: g.D(), M: g.M(), Nodes: nodes, Edges: edges, Beta: beta}
}

// BuildWithConfig attaches attention temperature and shared-layer configuration.
func BuildWithConfig(g *graph.Graph, beta float64, sharedEnabled bool, wShared [][]float64) ModelExport {
    base := Build(g, beta)
    base.Shared = &SharedConfig{Enabled: sharedEnabled, Matrix: wShared}
    return base
}

// SaveToFile writes the export to a JSON file.
func SaveToFile(me ModelExport, filename string) error {
    f, err := os.Create(filename)
    if err != nil {
        return err
    }
    defer f.Close()
    enc := json.NewEncoder(f)
    enc.SetIndent("", "  ")
    return enc.Encode(me)
}