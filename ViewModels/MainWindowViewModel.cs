using System;
using System.Collections.ObjectModel;
using System.IO;
using System.Threading.Tasks;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using ImageClassifier.Models;
using ImageClassifier.Services;

namespace ImageClassifier.ViewModels;

public partial class MainWindowViewModel : ViewModelBase
{
    private readonly ClassifierService _classifier;

    // ── Observable Properties ──────────────────────────────────────────────────

    [ObservableProperty] private string  _selectedImagePath = string.Empty;
    [ObservableProperty] private bool    _hasImage          = false;
    [ObservableProperty] private bool    _isLoading         = false;
    [ObservableProperty] private bool    _hasResults        = false;
    [ObservableProperty] private string  _topLabel          = "—";
    [ObservableProperty] private float   _topConfidence     = 0f;
    [ObservableProperty] private string  _statusMessage     = "Bir resim seçin";
    [ObservableProperty] private string  _confidenceText    = "";
    [ObservableProperty] private string  _errorMessage      = string.Empty;
    [ObservableProperty] private bool    _hasError          = false;

    public ObservableCollection<PredictionResult> Top5Results { get; } = [];

    public string ConfidencePercent => $"{TopConfidence * 100:F1}%";

    public MainWindowViewModel()
    {
        string baseDir     = AppContext.BaseDirectory;
        string modelPath   = Path.Combine(baseDir, "Assets", "mobilenetv2-10.onnx");
        string labelsPath  = Path.Combine(baseDir, "Assets", "imagenet_labels.txt");

        _classifier = new ClassifierService(modelPath, labelsPath);
    }

    // ── Commands ───────────────────────────────────────────────────────────────

    [RelayCommand]
    public void SetImagePath(string path)
    {
        if (!File.Exists(path)) return;

        SelectedImagePath = path;
        HasImage          = true;
        HasResults        = false;
        HasError          = false;
        TopLabel          = "—";
        TopConfidence     = 0f;
        StatusMessage     = "Resim yüklendi. Sınıflandır butonuna tıklayın.";
        Top5Results.Clear();
    }

    [RelayCommand]
    public async Task ClassifyAsync()
    {
        if (string.IsNullOrEmpty(SelectedImagePath)) return;

        IsLoading     = true;
        HasResults    = false;
        HasError      = false;
        StatusMessage = "Analiz ediliyor…";

        try
        {
            var results = await _classifier.ClassifyAsync(SelectedImagePath);

            Top5Results.Clear();
            foreach (var r in results)
                Top5Results.Add(r);

            if (results.Count > 0)
            {
                var top      = results[0];
                TopLabel     = top.Label;
                TopConfidence = top.Confidence;
                ConfidenceText = ConfidencePercent;
                HasResults   = true;
                StatusMessage = $"✅ Sınıflandırma tamamlandı!";
            }
        }
        catch (Exception ex)
        {
            ErrorMessage  = $"Hata: {ex.Message}";
            HasError      = true;
            StatusMessage = "❌ Sınıflandırma başarısız.";
        }
        finally
        {
            IsLoading = false;
        }
    }

    partial void OnTopConfidenceChanged(float value)
    {
        ConfidenceText = $"{value * 100:F1}%";
    }
}
