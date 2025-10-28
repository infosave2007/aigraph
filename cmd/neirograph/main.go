package main

import (
    "encoding/json"
    "flag"
    "fmt"
    "log"
    "net/http"
    "os"
    "strings"
    "gonum.org/v1/gonum/mat"

    "neirograph/internal/dataset"
    "neirograph/internal/export"
    "neirograph/internal/graph"
    "neirograph/internal/trainer"
)

// buildExperiment constructs the graph, generates tasks, and trains sequentially.
func buildExperiment(opt string) (*graph.Graph, *trainer.Trainer, []dataset.DataSet) {
    // Default: synthetic tasks
    if opt == "" || !strings.HasPrefix(opt, "uci:") {
        d := 2     // feature dimensionality
        m := d + 1 // linear classifier weight (including bias)
        g := graph.New(d, m)
        _ = g.AddVertex(0, []float64{0, 0})
        tr := trainer.NewTrainer(g, 0, 0.1)
        cats := dataset.NewLinearTask("cats", "red", d, 1000, 42, []float64{1.2, -0.6}, 0.1, 0.05)
        dogs := dataset.NewLinearTask("dogs", "blue", d, 1000, 43, []float64{-0.8, 1.0}, -0.2, 0.05)
        birds := dataset.NewLinearTask("birds", "green", d, 1000, 44, []float64{0.5, 0.3}, 0.0, 0.05)
        tr.TrainTaskPerceptron(cats)
        tr.TrainTaskPerceptron(dogs)
        tr.TrainTaskPerceptron(birds)
        tasks := []dataset.DataSet{cats, dogs, birds}
        return g, tr, tasks
    }
    // UCI: single binary dataset
    name := strings.TrimPrefix(opt, "uci:")
    // load dataset from data/
    ds, err := dataset.LoadUCI(name, "uci")
    if err != nil {
        log.Fatalf("failed to load UCI dataset: %v", err)
    }
    d := ds.Dim
    m := d + 1
    g := graph.New(d, m)
    // source vertex
    zeros := make([]float64, d)
    _ = g.AddVertex(0, zeros)
    tr := trainer.NewTrainer(g, 0, 0.1)
    tr.TrainTaskPerceptron(ds)
    tasks := []dataset.DataSet{ds}
    return g, tr, tasks
}

func runExperiment(opt string) {
    g, tr, tasks := buildExperiment(opt)
    // Evaluate accuracies across tasks after sequential training
    acc := tr.CompareAcc(tasks)
    fmt.Println("Accuracies after sequential training:")
    for name, a := range acc {
        fmt.Printf("  %s: %.3f\n", name, a)
    }
    // Export model to JSON
    me := export.BuildWithConfig(g, tr.Beta, tr.UseShared, denseToSlice(tr.WShared))
    if err := export.SaveToFile(me, "model_export.json"); err != nil {
        log.Fatalf("export failed: %v", err)
    }
    fmt.Println("Model exported to model_export.json")
}

func runServer() {
    g, tr, tasks := buildExperiment("")
    me := export.BuildWithConfig(g, tr.Beta, tr.UseShared, denseToSlice(tr.WShared))
    mux := http.NewServeMux()

    mux.HandleFunc("/export", func(w http.ResponseWriter, r *http.Request) {
        w.Header().Set("Content-Type", "application/json")
        enc := json.NewEncoder(w)
        enc.SetIndent("", "  ")
        _ = enc.Encode(me)
    })

    // Простой финообучающий эндпоинт: добавляет новую синтетическую задачу
    mux.HandleFunc("/finetune", func(w http.ResponseWriter, r *http.Request) {
        // Пример: add new task with random separator
        q := r.URL.Query()
        name := q.Get("name")
        if name == "" { name = "task" }
        color := q.Get("color")
        if color == "" { color = "purple" }
        if strings.HasPrefix(name, "uci:") {
            dsName := strings.TrimPrefix(name, "uci:")
            ds, err := dataset.LoadUCI(dsName, color)
            if err != nil {
                w.WriteHeader(http.StatusBadRequest)
                fmt.Fprintf(w, "{\"error\":\"%v\"}", err)
                return
            }
            tr.TrainTaskPerceptron(ds)
            tasks = append(tasks, ds)
            me = export.BuildWithConfig(g, tr.Beta, tr.UseShared, denseToSlice(tr.WShared))
            w.Header().Set("Content-Type", "application/json")
            fmt.Fprintf(w, "{\"status\":\"ok\",\"tasks\":%d}", len(tasks))
            return
        }
        d := g.D()
        wvec := []float64{0.9, -0.7}
        if d >= 2 {
            wvec = []float64{0.9, -0.7}
        }
        ds := dataset.NewLinearTask(name, color, d, 800, 99, wvec, 0.0, 0.05)
        tr.TrainTaskPerceptron(ds)
        tasks = append(tasks, ds)
        me = export.Build(g, tr.Beta)
        w.Header().Set("Content-Type", "application/json")
        fmt.Fprintf(w, "{\"status\":\"ok\",\"tasks\":%d}", len(tasks))
    })

    mux.HandleFunc("/metrics", func(w http.ResponseWriter, r *http.Request) {
        a := tr.CompareAcc(tasks)
        w.Header().Set("Content-Type", "application/json")
        enc := json.NewEncoder(w)
        enc.SetIndent("", "  ")
        _ = enc.Encode(a)
    })

    addr := ":8080"
    fmt.Println("Server listening on", addr)
    if err := http.ListenAndServe(addr, mux); err != nil {
        log.Fatal(err)
    }
}

func main() {
    cmd := flag.String("cmd", "experiment", "command: experiment | export | serve")
    dsOpt := flag.String("dataset", "", "dataset option: empty for synthetic or uci:<name>")
    flag.Parse()
    switch *cmd {
    case "experiment":
        runExperiment(*dsOpt)
    case "export":
        g, tr, _ := buildExperiment(*dsOpt)
        me := export.BuildWithConfig(g, tr.Beta, tr.UseShared, denseToSlice(tr.WShared))
        if err := export.SaveToFile(me, "model_export.json"); err != nil {
            log.Fatalf("export failed: %v", err)
        }
        fmt.Println("Model exported to model_export.json")
    case "serve":
        runServer()
    default:
        fmt.Fprintln(os.Stderr, "unknown cmd")
        os.Exit(1)
    }
}

// denseToSlice преобразует матрицу признаков в [][]float64, если она задана
func denseToSlice(m *mat.Dense) [][]float64 {
    if m == nil { return nil }
    r, c := m.Dims()
    out := make([][]float64, r)
    for i := 0; i < r; i++ {
        out[i] = make([]float64, c)
        for j := 0; j < c; j++ {
            out[i][j] = m.At(i, j)
        }
    }
    return out
}