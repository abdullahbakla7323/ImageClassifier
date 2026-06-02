# ML Image Classifier

A modern desktop application built with **Avalonia UI** and **ML.NET / ONNX Runtime** for image classification. It uses the pre-trained **MobileNetV2** model to classify images into ImageNet categories with top-5 confidence scores.

This project was built on macOS (MacBook Pro M3) as a school project demonstration.

## Features

- **Intuitive GUI**: Built with Avalonia UI (MVVM architecture).
- **Deep Learning Inference**: Runs MobileNetV2 ONNX model locally using ONNX Runtime.
- **Optimized Preprocessing**: Implements standard ImageNet preprocessing (256px resize followed by 224x224 center crop and float normalization).
- **Friendly Labels**: Emapped popular ImageNet categories to human-friendly terms with emojis.
- **Top-5 Predictions**: Shows the top 5 most likely classes with percentage confidence bars.
- **Cross-Platform**: Supports running on macOS, Windows, and Linux.

## Requirements

- **.NET 10 SDK** (or newer)
- Active internet connection (only for the first run, to automatically download the 13MB MobileNetV2 ONNX model and the ImageNet label file)

## Getting Started

1. **Clone or Open the Directory**:
   Navigate to the project folder:
   ```bash
   cd ~/Desktop/ImageClassifier
   ```

2. **Build the Project**:
   ```bash
   dotnet build
   ```

3. **Run the Application**:
   ```bash
   dotnet run
   ```

## Project Structure

- `Program.cs` / `App.axaml.cs`: Application entry point and lifetime management.
- [Services/ClassifierService.cs](file:///Users/abdullahbakla/Desktop/ImageClassifier/Services/ClassifierService.cs): Handles image loading, resizing, center-cropping, normalization, ONNX inference, and result mapping.
- [ViewModels/MainWindowViewModel.cs](file:///Users/abdullahbakla/Desktop/ImageClassifier/ViewModels/MainWindowViewModel.cs): Main application logic, reactive commands, and UI binding properties.
- [Views/MainWindow.axaml](file:///Users/abdullahbakla/Desktop/ImageClassifier/Views/MainWindow.axaml): Main user interface styled with a sleek, modern UI.
- `Models/`: Data models for predictions and results.
