namespace ImageClassifier.Models;

public record PredictionResult(string Label, float Confidence, int Rank);
