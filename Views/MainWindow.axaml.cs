using System;
using System.IO;
using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Media.Imaging;
using Avalonia.Platform.Storage;
using ImageClassifier.ViewModels;

namespace ImageClassifier.Views;

public partial class MainWindow : Window
{
    private MainWindowViewModel Vm => (MainWindowViewModel)DataContext!;

    public MainWindow()
    {
        InitializeComponent();
    }

    private async void OnSelectImageClicked(object? sender, RoutedEventArgs e)
    {
        var options = new FilePickerOpenOptions
        {
            Title         = "Resim Seçin",
            AllowMultiple = false,
            FileTypeFilter =
            [
                new FilePickerFileType("Resim Dosyaları")
                {
                    Patterns = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]
                },
                new FilePickerFileType("Tüm Dosyalar")
                {
                    Patterns = ["*"]
                }
            ]
        };

        var files = await StorageProvider.OpenFilePickerAsync(options);
        if (files.Count == 0) return;

        string path = files[0].Path.LocalPath;

        // Load bitmap into the named Image control
        try
        {
            var bitmap = new Bitmap(path);
            PreviewImage.Source = bitmap;
        }
        catch { /* ignore preview errors */ }

        // Update ViewModel
        Vm.SetImagePathCommand.Execute(path);

        // Auto-classify
        await Vm.ClassifyCommand.ExecuteAsync(null);
    }
}