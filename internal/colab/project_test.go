package colab

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"colab-g4-tgbot/internal/config"
)

func TestProjectPersistenceAndIsolation(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("HF_TOKEN", "fake-value-that-must-not-be-seeded")
	t.Setenv("COLAB_ALLOC_PROJECT", "")
	t.Setenv("COLAB_ALLOC_BACKEND", "")
	root := &config.Config{WorkDir: dir}
	child := &config.Config{BaseDir: dir, WorkDir: filepath.Join(dir, "instances", "beta")}
	m := NewManager(root, config.DefaultState(dir))
	other := NewManager(child, config.DefaultState(child.WorkDir))
	old := m.AllocationProject()
	if err := m.SaveAllocationProject(old, "demo-123"); err != nil {
		t.Fatal(err)
	}
	if err := m.SaveAllocationProject(old, "second-123"); err == nil {
		t.Fatal("stale edit succeeded")
	}
	if got := other.AllocationProject(); got.ID != "" || got.Backend != "auto" {
		t.Fatalf("inherited main billing project: %+v", got)
	}
	if vars := root.DeploymentVars(); len(vars) != 2 || vars["HF_TOKEN"] != "" {
		t.Fatal("unexpected seed values")
	}
	if err := other.SaveAllocationProject(other.AllocationProject(), "demo-456"); err != nil {
		t.Fatal(err)
	}
	reloaded := NewManager(child, other.state)
	env := reloaded.buildSubprocessEnv(false, nil)
	if !slices.Contains(env, "COLAB_ALLOC_PROJECT=demo-456") || !slices.Contains(env, "COLAB_ALLOC_BACKEND=public") {
		t.Fatal("backend missing after reload")
	}
	reloaded.current = &activeTask{}
	if err := reloaded.SaveAllocationProject(reloaded.AllocationProject(), ""); err == nil {
		t.Fatal("edited during task")
	}
	reloaded.current = nil
	if err := os.MkdirAll(filepath.Join(child.WorkDir, "logs"), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(child.WorkDir, "logs", "allocation_request.json"), []byte("{}"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := reloaded.SaveAllocationProject(reloaded.AllocationProject(), ""); err == nil {
		t.Fatal("lost pending request binding")
	}
	t.Setenv("COLAB_ALLOC_PROJECT", "process-123")
	if err := m.SaveAllocationProject(m.AllocationProject(), ""); err != nil {
		t.Fatal(err)
	}
	if m.AllocationProject().ID != "" || !slices.Contains(m.buildSubprocessEnv(false, nil), "COLAB_ALLOC_PROJECT=") {
		t.Fatal("clear did not override process default")
	}
}
