using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using ImageClassifier.Models;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;

namespace ImageClassifier.Services;

public sealed class ClassifierService : IDisposable
{
    // ImageNet normalization constants (RGB mean & std)
    private static readonly float[] Mean = [0.485f, 0.456f, 0.406f];
    private static readonly float[] Std  = [0.229f, 0.224f, 0.225f];

    private const int InputSize  = 224;   // final crop size
    private const int ResizeSize = 256;   // resize shortest edge first, then center-crop
    private const string InputName  = "input";
    private const string OutputName = "output";

    private readonly InferenceSession _session;
    private readonly string[]         _labels;

    // ── Friendly label overrides for common ImageNet classes ──────────────────
    // Maps ImageNet label substrings → human-friendly display names (Türkçe/EN)
    private static readonly Dictionary<string, string> FriendlyNames = new(StringComparer.OrdinalIgnoreCase)
    {
        // Animals
        { "Egyptian cat",     "Kedi 🐱"       },
        { "tabby",            "Kedi (tekir) 🐱"},
        { "Persian cat",      "Kedi (İran) 🐱" },
        { "tiger cat",        "Kedi (kaplan desenli) 🐱" },
        { "Siamese cat",      "Siyam Kedisi 🐱"},
        { "Angora",           "Ankara Kedisi 🐱"},
        { "golden retriever", "Golden Retriever 🐶"},
        { "Labrador",         "Labrador 🐶"    },
        { "German shepherd",  "Alman Çoban Köpeği 🐶"},
        { "poodle",           "Kaniş 🐶"       },
        { "husky",            "Husky 🐶"       },
        { "beagle",           "Beagle 🐶"      },
        { "ox",               "İnek / Öküz 🐄" },
        { "cow",              "İnek 🐄"        },
        { "water buffalo",    "Manda 🐃"       },
        { "bison",            "Bizon 🐂"       },
        { "horse",            "At 🐎"          },
        { "zebra",            "Zebra 🦓"       },
        { "lion",             "Aslan 🦁"       },
        { "tiger",            "Kaplan 🐯"      },
        { "elephant",         "Fil 🐘"         },
        { "bear",             "Ayı 🐻"         },
        { "wolf",             "Kurt 🐺"        },
        { "fox",              "Tilki 🦊"       },
        { "rabbit",           "Tavşan 🐰"      },
        { "squirrel",         "Sincap 🐿️"     },
        { "bird",             "Kuş 🐦"         },
        { "eagle",            "Kartal 🦅"      },
        { "parrot",           "Papağan 🦜"     },
        { "penguin",          "Penguen 🐧"     },
        { "flamingo",         "Flamingo 🦩"    },
        { "goldfish",         "Japon Balığı 🐠"},
        { "shark",            "Köpekbalığı 🦈" },
        { "dolphin",          "Yunus 🐬"       },
        { "whale",            "Balina 🐳"      },
        { "frog",             "Kurbağa 🐸"     },
        { "snake",            "Yılan 🐍"       },
        { "turtle",           "Kaplumbağa 🐢"  },
        { "monkey",           "Maymun 🐒"      },
        // Vehicles
        { "car",              "Araba 🚗"       },
        { "sports car",       "Spor Araba 🏎️" },
        { "convertible",      "Cabrio 🚗"      },
        { "jeep",             "Jeep 🚙"        },
        { "ambulance",        "Ambulans 🚑"    },
        { "police van",       "Polis Arabası 🚓"},
        { "bus",              "Otobüs 🚌"      },
        { "truck",            "Kamyon 🚛"      },
        { "pickup",           "Kamyonet 🚐"    },
        { "bicycle",          "Bisiklet 🚲"    },
        { "motorcycle",       "Motosiklet 🏍️" },
        { "airplane",         "Uçak ✈️"        },
        { "airliner",         "Uçak ✈️"        },
        { "warplane",         "Savaş Uçağı ✈️" },
        { "ship",             "Gemi 🚢"        },
        { "boat",             "Bot ⛵"         },
        { "canoe",            "Kano 🛶"        },
        { "train",            "Tren 🚂"        },
        { "helicopter",       "Helikopter 🚁"  },
        // Food
        { "pizza",            "Pizza 🍕"       },
        { "hamburger",        "Burger 🍔"      },
        { "hot dog",          "Sosisli Sandviç 🌭"},
        { "banana",           "Muz 🍌"         },
        { "apple",            "Elma 🍎"        },
        { "orange",           "Portakal 🍊"    },
        { "broccoli",         "Brokoli 🥦"     },
        { "strawberry",       "Çilek 🍓"       },
        { "coffee",           "Kahve ☕"       },
        // Objects
        { "laptop",           "Laptop 💻"      },
        { "keyboard",         "Klavye ⌨️"      },
        { "mouse",            "Fare 🖱️"       },
        { "monitor",          "Monitör 🖥️"    },
        { "phone",            "Telefon 📱"     },
        { "remote control",   "Uzaktan Kumanda 📺"},
        { "book",             "Kitap 📚"       },
        { "chair",            "Sandalye 🪑"    },
        { "table",            "Masa 🪞"        },
        { "sunglasses",       "Güneş Gözlüğü 🕶️"},
        { "backpack",         "Sırt Çantası 🎒"},
        { "umbrella",         "Şemsiye ☂️"     },
        { "clock",            "Saat ⏰"        },
        { "basketball",       "Basketbol Topu 🏀"},
        { "soccer ball",      "Futbol Topu ⚽" },
        { "tennis ball",      "Tenis Topu 🎾"  },
        // Nature
        { "volcano",          "Yanardağ 🌋"    },
        { "mountain",         "Dağ ⛰️"        },
        { "beach",            "Plaj 🏖️"       },
        { "mushroom",         "Mantar 🍄"      },
        { "flower",           "Çiçek 🌸"       },
        { "daisy",            "Papatya 🌼"     },
    };

    public ClassifierService(string modelPath, string labelsPath)
    {
        var opts = new SessionOptions();
        opts.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;

        _session = new InferenceSession(modelPath, opts);
        _labels  = File.ReadAllLines(labelsPath);
    }

    public async Task<List<PredictionResult>> ClassifyAsync(string imagePath)
    {
        return await Task.Run(() => Classify(imagePath));
    }

    private List<PredictionResult> Classify(string imagePath)
    {
        // 1. Load & pre-process image
        float[] tensor = PreprocessImage(imagePath);

        // 2. Build input tensor  [1, 3, 224, 224]  NCHW
        var dims   = new[] { 1, 3, InputSize, InputSize };
        var input  = new DenseTensor<float>(tensor, dims);
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(InputName, input)
        };

        // 3. Run inference
        using var results = _session.Run(inputs);
        var logits = results.First(r => r.Name == OutputName)
                            .AsEnumerable<float>()
                            .ToArray();

        // 4. Softmax → probabilities
        float[] probs = Softmax(logits);

        // 5. Top-5
        var top5 = probs
            .Select((p, i) => (Prob: p, Index: i))
            .OrderByDescending(x => x.Prob)
            .Take(5)
            .Select((x, rank) => new PredictionResult(
                Label:      MakeFriendlyLabel(_labels[x.Index]),
                Confidence: x.Prob,
                Rank:       rank + 1))
            .ToList();

        return top5;
    }

    /// <summary>
    /// Standard ImageNet preprocessing:
    ///   1. Resize shortest edge to 256 (keep aspect ratio)
    ///   2. Center-crop to 224×224
    ///   3. Normalize with ImageNet mean/std
    /// </summary>
    private static float[] PreprocessImage(string imagePath)
    {
        using var image = Image.Load<Rgb24>(imagePath);

        image.Mutate(ctx =>
        {
            // Step 1: resize shortest edge to ResizeSize (256), keep aspect ratio
            int w = image.Width, h = image.Height;
            int newW, newH;
            if (w < h)
            {
                newW = ResizeSize;
                newH = (int)Math.Round((double)h / w * ResizeSize);
            }
            else
            {
                newH = ResizeSize;
                newW = (int)Math.Round((double)w / h * ResizeSize);
            }
            ctx.Resize(newW, newH, KnownResamplers.Bicubic);

            // Step 2: center-crop to 224×224
            int cropX = (newW - InputSize) / 2;
            int cropY = (newH - InputSize) / 2;
            ctx.Crop(new Rectangle(cropX, cropY, InputSize, InputSize));
        });

        // Step 3: to float tensor [C, H, W] and normalize
        int total  = 3 * InputSize * InputSize;
        var tensor = new float[total];
        int stride = InputSize * InputSize;

        for (int y = 0; y < InputSize; y++)
        {
            for (int x = 0; x < InputSize; x++)
            {
                var px  = image[x, y];
                int pos = y * InputSize + x;

                tensor[0 * stride + pos] = (px.R / 255f - Mean[0]) / Std[0];
                tensor[1 * stride + pos] = (px.G / 255f - Mean[1]) / Std[1];
                tensor[2 * stride + pos] = (px.B / 255f - Mean[2]) / Std[2];
            }
        }
        return tensor;
    }

    private static float[] Softmax(float[] logits)
    {
        float max  = logits.Max();
        var   exps = logits.Select(l => MathF.Exp(l - max)).ToArray();
        float sum  = exps.Sum();
        return exps.Select(e => e / sum).ToArray();
    }

    /// <summary>
    /// Returns a friendly, human-readable label. Checks the FriendlyNames map
    /// (case-insensitive substring match) before falling back to a cleaned raw label.
    /// </summary>
    private static string MakeFriendlyLabel(string raw)
    {
        // Raw ImageNet label may look like: "ox" or "tabby, tabby cat"
        string cleaned = raw.Split(',')[0].Trim();

        // Exact match first
        if (FriendlyNames.TryGetValue(cleaned, out string? exact))
            return exact;

        // Substring match — find first key that appears in the raw label
        foreach (var kv in FriendlyNames)
        {
            if (raw.Contains(kv.Key, StringComparison.OrdinalIgnoreCase))
                return kv.Value;
        }

        // Fallback: capitalize and return cleaned label
        return cleaned.Length == 0 ? raw :
               char.ToUpper(cleaned[0]) + cleaned[1..];
    }

    public void Dispose() => _session.Dispose();
}
