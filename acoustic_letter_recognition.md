# Архитектура и алгоритмическая база для консольного приложения распознавания букв по звуку на C++

## 1. DSP Pipeline (Обработка сигнала)

### 1.1 STFT (Short-Time Fourier Transform) в реальном времени

STFT разбивает сигнал на короткие перекрывающиеся фреймы и применяет БПФ к каждому фрейму.

**Алгоритм:**
1. **Фрейминг**: Разбиваем сигнал на фреймы длиной `N` (обычно 256-1024 сэмплов) с шагом `hop_size` (обычно N/2 или N/4).
2. **Оконная функция**: Применяем окно Хэмминга к каждому фрейму для уменьшения спектральных утечек.
3. **БПФ**: Вычисляем БПФ для каждого фрейма.
4. **Магнитудный спектр**: Берем модуль комплексных коэффициентов БПФ.

**Формула окна Хэмминга:**
```
w[n] = 0.54 - 0.46 * cos(2π * n / (N-1)), где 0 ≤ n < N
```

**Реализация:**
```cpp
void applyHammingWindow(std::vector<double>& frame) {
    int N = frame.size();
    for (int n = 0; n < N; ++n) {
        double window = 0.54 - 0.46 * cos(2.0 * M_PI * n / (N - 1));
        frame[n] *= window;
    }
}

std::vector<std::complex<double>> fft(const std::vector<double>& signal) {
    // Реализация БПФ (например, алгоритм Кули-Тьюки)
    // Для краткости опущена, можно использовать готовую библиотеку
}

std::vector<std::vector<double>> computeSTFT(const std::vector<double>& audio, 
                                              int frameSize, 
                                              int hopSize) {
    std::vector<std::vector<double>> spectrogram;
    
    for (size_t i = 0; i + frameSize <= audio.size(); i += hopSize) {
        std::vector<double> frame(audio.begin() + i, audio.begin() + i + frameSize);
        applyHammingWindow(frame);
        
        auto spectrum = fft(frame);
        std::vector<double> magnitude;
        
        for (int j = 0; j <= frameSize / 2; ++j) {
            magnitude.push_back(std::abs(spectrum[j]));
        }
        
        spectrogram.push_back(magnitude);
    }
    
    return spectrogram;
}
```

### 1.2 Извлечение признаков: MFCC вручную

**Шаги расчета MFCC:**

1. **Предобработка**: Предварительная эмфаза для усиления высоких частот.
   ```
   y[n] = x[n] - α * x[n-1], где α ≈ 0.97
   ```

2. **STFT**: Получаем спектрограмму (см. выше).

3. **Мел-фильтры**: Создаем треугольные фильтры на мел-шкале.
   
   **Формула перевода частоты в мел-шкалу:**
   ```
   mel(f) = 2595 * log10(1 + f/700)
   ```
   
   **Обратная формула:**
   ```
   f(mel) = 700 * (10^(mel/2595) - 1)
   ```

4. **Энергия в полосах**: Умножаем спектр на каждый фильтр и суммируем энергию.

5. **Логарифмирование**: Берем логарифм от энергии в каждой полосе.
   ```
   E_log[k] = log(E[k] + ε), где ε - малое число для избежания log(0)
   ```

6. **DCT (Дискретное косинусное преобразование)**: Применяем DCT-II к логарифмам энергий.
   ```
   MFCC[q] = Σ(k=0 to K-1) E_log[k] * cos(π * q * (k + 0.5) / K), где q = 0..Q-1
   ```

**Реализация:**
```cpp
class MFCCExtractor {
private:
    int sampleRate;
    int numFilters;
    int numCoeffs;
    std::vector<std::vector<double>> melFilters;
    
public:
    MFCCExtractor(int sr, int filters, int coeffs) 
        : sampleRate(sr), numFilters(filters), numCoeffs(coeffs) {
        createMelFilters();
    }
    
    void createMelFilters() {
        double fMin = 0.0;
        double fMax = sampleRate / 2.0;
        
        double melMin = 2595.0 * log10(1.0 + fMin / 700.0);
        double melMax = 2595.0 * log10(1.0 + fMax / 700.0);
        
        std::vector<double> melPoints(numFilters + 2);
        for (int i = 0; i < numFilters + 2; ++i) {
            melPoints[i] = melMin + i * (melMax - melMin) / (numFilters + 1);
        }
        
        std::vector<double> freqPoints(numFilters + 2);
        for (int i = 0; i < numFilters + 2; ++i) {
            freqPoints[i] = 700.0 * (pow(10.0, melPoints[i] / 2595.0) - 1.0);
        }
        
        int fftSize = 512; // Пример
        melFilters.resize(numFilters, std::vector<double>(fftSize / 2 + 1, 0.0));
        
        for (int m = 0; m < numFilters; ++m) {
            int idx1 = freqPoints[m] * fftSize / sampleRate;
            int idx2 = freqPoints[m + 1] * fftSize / sampleRate;
            int idx3 = freqPoints[m + 2] * fftSize / sampleRate;
            
            for (int k = idx1; k < idx2 && k < fftSize / 2 + 1; ++k) {
                melFilters[m][k] = (k - idx1) / (double)(idx2 - idx1);
            }
            for (int k = idx2; k < idx3 && k < fftSize / 2 + 1; ++k) {
                melFilters[m][k] = (idx3 - k) / (double)(idx3 - idx2);
            }
        }
    }
    
    std::vector<double> extract(const std::vector<double>& spectrum) {
        std::vector<double> energies(numFilters, 0.0);
        
        // Энергия в полосах
        for (int m = 0; m < numFilters; ++m) {
            for (size_t k = 0; k < spectrum.size(); ++k) {
                energies[m] += spectrum[k] * melFilters[m][k];
            }
            energies[m] = std::max(energies[m], 1e-10);
        }
        
        // Логарифмирование
        for (int m = 0; m < numFilters; ++m) {
            energies[m] = log(energies[m]);
        }
        
        // DCT
        std::vector<double> mfcc(numCoeffs, 0.0);
        for (int q = 0; q < numCoeffs; ++q) {
            for (int m = 0; m < numFilters; ++m) {
                mfcc[q] += energies[m] * cos(M_PI * q * (m + 0.5) / numFilters);
            }
        }
        
        return mfcc;
    }
};
```

## 2. Алгоритм сопоставления (Matching)

### 2.1 DTW (Dynamic Time Warping)

DTW находит оптимальное выравнивание между двумя временными последовательностями разной длины.

**Формула расстояния в матрице DTW:**

Пусть есть две последовательности:
- X = [x₁, x₂, ..., xₙ] длиной n
- Y = [y₁, y₂, ..., yₘ] длиной m

Расстояние между точками:
```
d(i, j) = ||xᵢ - yⱼ||² (евклидово расстояние)
```

Рекуррентная формула для накопленного расстояния:
```
D(i, j) = d(i, j) + min(D(i-1, j), D(i, j-1), D(i-1, j-1))
```

Граничные условия:
```
D(0, 0) = d(0, 0)
D(i, 0) = Σ(k=1 to i) d(k, 0)
D(0, j) = Σ(k=1 to j) d(0, k)
```

Итоговое расстояние DTW:
```
DTW(X, Y) = D(n, m)
```

### 2.2 Оптимизированная реализация DTW (использование двух строк)

```cpp
double dtwOptimized(const std::vector<std::vector<double>>& sequence1,
                    const std::vector<std::vector<double>>& sequence2) {
    int n = sequence1.size();
    int m = sequence2.size();
    
    if (n == 0 || m == 0) return std::numeric_limits<double>::infinity();
    
    // Используем только две строки вместо полной матрицы
    std::vector<double> prev(m + 1, std::numeric_limits<double>::infinity());
    std::vector<double> curr(m + 1, std::numeric_limits<double>::infinity());
    
    prev[0] = 0.0;
    
    for (int i = 1; i <= n; ++i) {
        curr[0] = std::numeric_limits<double>::infinity();
        
        for (int j = 1; j <= m; ++j) {
            // Евклидово расстояние между векторами признаков
            double dist = 0.0;
            for (size_t k = 0; k < sequence1[i-1].size(); ++k) {
                double diff = sequence1[i-1][k] - sequence2[j-1][k];
                dist += diff * diff;
            }
            
            curr[j] = dist + std::min({prev[j], curr[j-1], prev[j-1]});
        }
        
        std::swap(prev, curr);
    }
    
    return prev[m];
}
```

### 2.3 Обработка временной вариативности

DTW автоматически обрабатывает разную скорость написания буквы за счет:
- **Нелинейного выравнивания**: Алгоритм находит оптимальный путь через матрицу расстояний, позволяя "растягивать" или "сжимать" временную ось.
- **Ограничение пути (окно Сакоэ-Чиба)**: Ограничиваем область поиска диагональной полосой шириной `w`:
  ```
  |i - j| ≤ w
  ```
  Это ускоряет вычисления и предотвращает нереалистичные выравнивания.

**Реализация с окном Сакоэ-Чиба:**
```cpp
double dtwWithWindow(const std::vector<std::vector<double>>& seq1,
                     const std::vector<std::vector<double>>& seq2,
                     int window) {
    int n = seq1.size();
    int m = seq2.size();
    
    std::vector<double> prev(m + 1, std::numeric_limits<double>::infinity());
    std::vector<double> curr(m + 1, std::numeric_limits<double>::infinity());
    
    prev[0] = 0.0;
    
    for (int i = 1; i <= n; ++i) {
        curr[0] = std::numeric_limits<double>::infinity();
        
        int jStart = std::max(1, i - window);
        int jEnd = std::min(m, i + window);
        
        for (int j = 1; j < jStart; ++j) {
            curr[j] = std::numeric_limits<double>::infinity();
        }
        
        for (int j = jStart; j <= jEnd; ++j) {
            double dist = 0.0;
            for (size_t k = 0; k < seq1[i-1].size(); ++k) {
                double diff = seq1[i-1][k] - seq2[j-1][k];
                dist += diff * diff;
            }
            
            curr[j] = dist + std::min({prev[j], curr[j-1], prev[j-1]});
        }
        
        for (int j = jEnd + 1; j <= m; ++j) {
            curr[j] = std::numeric_limits<double>::infinity();
        }
        
        std::swap(prev, curr);
    }
    
    return prev[m];
}
```

## 3. Логика сегментации

### 3.1 Определение начала и конца жеста

Используем комбинацию энергии сигнала и частоты пересечения нуля (ZCR).

**Энергия фрейма:**
```
E = Σ(n=0 to N-1) x[n]²
```

**Частота пересечения нуля (ZCR):**
```
ZCR = (1 / (2N)) * Σ(n=1 to N-1) |sgn(x[n]) - sgn(x[n-1])|
где sgn(x) = 1 если x ≥ 0, иначе -1
```

**Алгоритм сегментации:**
1. Вычисляем энергию и ZCR для каждого фрейма.
2. Определяем пороги (адаптивные или фиксированные).
3. Начало жеста: когда энергия превышает порог в течение нескольких последовательных фреймов.
4. Конец жеста: когда энергия падает ниже порога в течение нескольких последовательных фреймов.

**Реализация:**
```cpp
struct Segment {
    size_t startFrame;
    size_t endFrame;
};

std::vector<Segment> segmentAudio(const std::vector<double>& audio,
                                   int frameSize,
                                   int hopSize,
                                   double energyThreshold,
                                   int minConsecutiveFrames) {
    std::vector<Segment> segments;
    std::vector<double> energies;
    
    // Вычисляем энергию для каждого фрейма
    for (size_t i = 0; i + frameSize <= audio.size(); i += hopSize) {
        double energy = 0.0;
        for (int j = 0; j < frameSize; ++j) {
            energy += audio[i + j] * audio[i + j];
        }
        energies.push_back(energy);
    }
    
    bool inSegment = false;
    int consecutiveAbove = 0;
    int consecutiveBelow = 0;
    size_t segmentStart = 0;
    
    for (size_t i = 0; i < energies.size(); ++i) {
        if (!inSegment) {
            if (energies[i] > energyThreshold) {
                consecutiveAbove++;
                if (consecutiveAbove >= minConsecutiveFrames) {
                    inSegment = true;
                    segmentStart = i;
                    consecutiveBelow = 0;
                }
            } else {
                consecutiveAbove = 0;
            }
        } else {
            if (energies[i] < energyThreshold) {
                consecutiveBelow++;
                if (consecutiveBelow >= minConsecutiveFrames) {
                    inSegment = false;
                    segments.push_back({segmentStart, i - consecutiveBelow});
                    consecutiveAbove = 0;
                }
            } else {
                consecutiveBelow = 0;
            }
        }
    }
    
    // Если сегмент не закрылся
    if (inSegment) {
        segments.push_back({segmentStart, energies.size() - 1});
    }
    
    return segments;
}
```

## 4. Программная архитектура

### 4.1 Класс AudioAnalyzer

```cpp
#include <vector>
#include <string>
#include <map>
#include <mutex>
#include <queue>
#include <thread>
#include <atomic>

struct LetterTemplate {
    std::string letter;
    std::vector<std::vector<double>> mfccSequence; // Временная последовательность MFCC
};

class AudioAnalyzer {
private:
    int sampleRate;
    int frameSize;
    int hopSize;
    int numMelFilters;
    int numMFCCCoeffs;
    
    MFCCExtractor mfccExtractor;
    std::map<std::string, LetterTemplate> templates;
    
    // Буфер для обмена данными
    std::queue<std::vector<double>> audioBuffer;
    std::mutex bufferMutex;
    std::atomic<bool> isRunning{false};
    
    // Текущий буфер для накопления аудио
    std::vector<double> currentAudio;
    
    // Параметры сегментации
    double energyThreshold;
    int minConsecutiveFrames;
    
public:
    AudioAnalyzer(int sr = 16000, int fs = 512, int hs = 256, 
                  int filters = 26, int coeffs = 13)
        : sampleRate(sr), frameSize(fs), hopSize(hs),
          numMelFilters(filters), numMFCCCoeffs(coeffs),
          mfccExtractor(sr, filters, coeffs),
          energyThreshold(1000.0), minConsecutiveFrames(3) {}
    
    // Добавление шаблона буквы
    void addTemplate(const std::string& letter, 
                     const std::vector<std::vector<double>>& mfccSequence) {
        LetterTemplate tmpl;
        tmpl.letter = letter;
        tmpl.mfccSequence = mfccSequence;
        templates[letter] = tmpl;
    }
    
    // Загрузка шаблонов из файла
    void loadTemplates(const std::string& filename) {
        // Реализация загрузки из файла
    }
    
    // Сохранение шаблонов в файл
    void saveTemplates(const std::string& filename) {
        // Реализация сохранения в файл
    }
    
    // Добавление аудио данных в буфер
    void pushAudioData(const std::vector<double>& audioChunk) {
        std::lock_guard<std::mutex> lock(bufferMutex);
        audioBuffer.push(audioChunk);
    }
    
    // Основной цикл обработки
    void processStream() {
        isRunning = true;
        
        while (isRunning) {
            std::vector<double> chunk;
            
            {
                std::lock_guard<std::mutex> lock(bufferMutex);
                if (!audioBuffer.empty()) {
                    chunk = audioBuffer.front();
                    audioBuffer.pop();
                }
            }
            
            if (!chunk.empty()) {
                // Добавляем в текущий буфер
                currentAudio.insert(currentAudio.end(), chunk.begin(), chunk.end());
                
                // Сегментируем аудио
                auto segments = segmentAudio(currentAudio, frameSize, hopSize, 
                                            energyThreshold, minConsecutiveFrames);
                
                // Обрабатываем каждый сегмент
                for (const auto& seg : segments) {
                    std::vector<double> segmentAudio(
                        currentAudio.begin() + seg.startFrame * hopSize,
                        currentAudio.begin() + (seg.endFrame + 1) * hopSize
                    );
                    
                    // Извлекаем MFCC
                    auto mfccSequence = extractMFCCSequence(segmentAudio);
                    
                    // Распознаем букву
                    std::string recognized = recognizeLetter(mfccSequence);
                    
                    // Вывод результата
                    std::cout << "Распознана буква: " << recognized << std::endl;
                }
                
                // Очищаем обработанные данные (оптимизация памяти)
                if (!segments.empty()) {
                    size_t keepFrom = segments.back().endFrame * hopSize;
                    if (keepFrom < currentAudio.size()) {
                        std::vector<double> remaining(
                            currentAudio.begin() + keepFrom,
                            currentAudio.end()
                        );
                        currentAudio = remaining;
                    }
                }
            }
            
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    
    // Остановка обработки
    void stop() {
        isRunning = false;
    }
    
private:
    // Извлечение последовательности MFCC для аудио
    std::vector<std::vector<double>> extractMFCCSequence(
            const std::vector<double>& audio) {
        std::vector<std::vector<double>> mfccSequence;
        
        for (size_t i = 0; i + frameSize <= audio.size(); i += hopSize) {
            std::vector<double> frame(audio.begin() + i, audio.begin() + i + frameSize);
            
            // Предварительная эмфаза
            for (size_t j = frame.size() - 1; j > 0; --j) {
                frame[j] -= 0.97 * frame[j-1];
            }
            
            // Применяем окно Хэмминга
            applyHammingWindow(frame);
            
            // Получаем спектр (упрощенно)
            std::vector<double> spectrum = computeMagnitudeSpectrum(frame);
            
            // Извлекаем MFCC
            auto mfcc = mfccExtractor.extract(spectrum);
            mfccSequence.push_back(mfcc);
        }
        
        return mfccSequence;
    }
    
    // Распознавание буквы
    std::string recognizeLetter(const std::vector<std::vector<double>>& mfccSequence) {
        if (templates.empty() || mfccSequence.empty()) {
            return "?";
        }
        
        std::string bestLetter;
        double bestScore = std::numeric_limits<double>::infinity();
        
        for (const auto& pair : templates) {
            const auto& tmpl = pair.second;
            
            // Вычисляем DTW расстояние
            double distance = dtwWithWindow(mfccSequence, tmpl.mfccSequence, 20);
            
            // Нормализуем по длине
            double normalizedDistance = distance / (mfccSequence.size() + tmpl.mfccSequence.size());
            
            if (normalizedDistance < bestScore) {
                bestScore = normalizedDistance;
                bestLetter = tmpl.letter;
            }
        }
        
        // Порог уверенности
        if (bestScore > 0.5) {
            return "?";
        }
        
        return bestLetter;
    }
    
    // Вспомогательные функции
    void applyHammingWindow(std::vector<double>& frame) {
        int N = frame.size();
        for (int n = 0; n < N; ++n) {
            double window = 0.54 - 0.46 * cos(2.0 * M_PI * n / (N - 1));
            frame[n] *= window;
        }
    }
    
    std::vector<double> computeMagnitudeSpectrum(const std::vector<double>& frame) {
        // Упрощенная реализация - в реальности нужно БПФ
        std::vector<double> spectrum(frame.size() / 2 + 1);
        // Здесь должна быть реализация БПФ
        return spectrum;
    }
};
```

### 4.2 Организация буфера обмена данными

**Архитектура потоков:**

1. **Поток захвата аудио** (Audio Capture Thread):
   - Читает данные с микрофона через PortAudio или аналогичную библиотеку
   - Разбивает на чанки (например, по 1024 сэмпла)
   - Помещает чанки в очередь `audioBuffer`

2. **Поток обработки** (Processing Thread):
   - Забирает чанки из очереди
   - Накопливает аудио в `currentAudio`
   - Выполняет сегментацию и распознавание
   - Выводит результаты

**Синхронизация:**
- Используется `std::mutex` для защиты очереди `audioBuffer`
- `std::atomic<bool>` для управления состоянием потока
- Очередь реализована как `std::queue<std::vector<double>>`

**Пример организации:**
```cpp
class AudioCapture {
private:
    AudioAnalyzer& analyzer;
    std::thread captureThread;
    std::atomic<bool> running{false};
    
public:
    AudioCapture(AudioAnalyzer& anal) : analyzer(anal) {}
    
    void start() {
        running = true;
        captureThread = std::thread([this]() {
            std::vector<double> chunk(1024);
            
            while (running) {
                // Чтение с микрофона (псевдокод)
                // readFromMicrophone(chunk.data(), chunk.size());
                
                // Имитация для примера
                for (auto& sample : chunk) {
                    sample = (rand() % 1000) / 1000.0 - 0.5;
                }
                
                analyzer.pushAudioData(chunk);
                
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        });
    }
    
    void stop() {
        running = false;
        if (captureThread.joinable()) {
            captureThread.join();
        }
    }
};

// Основная программа
int main() {
    AudioAnalyzer analyzer(16000, 512, 256, 26, 13);
    
    // Загрузка шаблонов
    // analyzer.loadTemplates("templates.dat");
    
    AudioCapture capture(analyzer);
    
    // Запуск потоков
    std::thread processingThread([&analyzer]() {
        analyzer.processStream();
    });
    
    capture.start();
    
    // Ожидание остановки (например, по нажатию клавиши)
    std::cin.get();
    
    capture.stop();
    analyzer.stop();
    
    if (processingThread.joinable()) {
        processingThread.join();
    }
    
    return 0;
}
```

## 5. Математические формулы

### 5.1 Окно Хэмминга
```
w[n] = 0.54 - 0.46 * cos(2π * n / (N-1)), где 0 ≤ n < N
```

### 5.2 Мел-шкала
```
mel(f) = 2595 * log10(1 + f/700)
f(mel) = 700 * (10^(mel/2595) - 1)
```

### 5.3 DCT-II для MFCC
```
MFCC[q] = Σ(k=0 to K-1) E_log[k] * cos(π * q * (k + 0.5) / K)
```

### 5.4 DTW расстояние
```
d(i, j) = ||xᵢ - yⱼ||²
D(i, j) = d(i, j) + min(D(i-1, j), D(i, j-1), D(i-1, j-1))
DTW(X, Y) = D(n, m)
```

### 5.5 Энергия фрейма
```
E = Σ(n=0 to N-1) x[n]²
```

### 5.6 Частота пересечения нуля
```
ZCR = (1 / (2N)) * Σ(n=1 to N-1) |sgn(x[n]) - sgn(x[n-1])|
```

## 6. Полный пример кода ядра DTW

```cpp
#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>
#include <iostream>

/**
 * Оптимизированная реализация DTW с использованием двух строк
 * Время: O(n*m), Память: O(min(n,m))
 */
double dtwCore(const std::vector<std::vector<double>>& sequence1,
               const std::vector<std::vector<double>>& sequence2,
               int window = -1) {
    int n = sequence1.size();
    int m = sequence2.size();
    
    if (n == 0 || m == 0) {
        return std::numeric_limits<double>::infinity();
    }
    
    // Инициализация двух строк
    std::vector<double> prev(m + 1, std::numeric_limits<double>::infinity());
    std::vector<double> curr(m + 1, std::numeric_limits<double>::infinity());
    
    prev[0] = 0.0;
    
    // Размер окна (если не задан, используем полную матрицу)
    int win = (window > 0) ? window : std::max(n, m);
    
    for (int i = 1; i <= n; ++i) {
        // Определяем диапазон j с учетом окна Сакоэ-Чиба
        int jStart = std::max(1, i - win);
        int jEnd = std::min(m, i + win);
        
        // Инициализация границ
        curr[0] = std::numeric_limits<double>::infinity();
        for (int j = 1; j < jStart; ++j) {
            curr[j] = std::numeric_limits<double>::infinity();
        }
        
        // Вычисление DTW для текущего диапазона
        for (int j = jStart; j <= jEnd; ++j) {
            // Евклидово расстояние между векторами признаков
            double dist = 0.0;
            size_t dim = std::min(sequence1[i-1].size(), sequence2[j-1].size());
            
            for (size_t k = 0; k < dim; ++k) {
                double diff = sequence1[i-1][k] - sequence2[j-1][k];
                dist += diff * diff;
            }
            
            // Рекуррентная формула DTW
            double fromTop = prev[j];
            double fromLeft = curr[j-1];
            double fromDiag = prev[j-1];
            
            curr[j] = dist + std::min({fromTop, fromLeft, fromDiag});
        }
        
        // Инициализация правой границы
        for (int j = jEnd + 1; j <= m; ++j) {
            curr[j] = std::numeric_limits<double>::infinity();
        }
        
        // Переход к следующей строке
        std::swap(prev, curr);
    }
    
    return prev[m];
}

/**
 * Версия с нормализацией по длине последовательностей
 */
double dtwNormalized(const std::vector<std::vector<double>>& seq1,
                     const std::vector<std::vector<double>>& seq2,
                     int window = -1) {
    double distance = dtwCore(seq1, seq2, window);
    double totalLength = seq1.size() + seq2.size();
    
    if (totalLength == 0) {
        return std::numeric_limits<double>::infinity();
    }
    
    return distance / totalLength;
}

// Пример использования
int main() {
    // Пример последовательностей MFCC (3 коэффициента для простоты)
    std::vector<std::vector<double>> seq1 = {
        {0.1, 0.2, 0.3},
        {0.2, 0.3, 0.4},
        {0.3, 0.4, 0.5},
        {0.4, 0.5, 0.6}
    };
    
    std::vector<std::vector<double>> seq2 = {
        {0.15, 0.25, 0.35},
        {0.25, 0.35, 0.45},
        {0.35, 0.45, 0.55}
    };
    
    double distance = dtwCore(seq1, seq2, 2);
    double normalized = dtwNormalized(seq1, seq2, 2);
    
    std::cout << "DTW расстояние: " << distance << std::endl;
    std::cout << "Нормализованное расстояние: " << normalized << std::endl;
    
    return 0;
}
```

## Заключение

Предложенная архитектура обеспечивает:

1. **Обработку в реальном времени**: Потоковая обработка с буферизацией данных
2. **Эффективное использование памяти**: Оптимизированный DTW с O(min(n,m)) памятью
3. **Устойчивость к вариативности**: DTW с окном Сакоэ-Чиба для обработки разной скорости
4. **Надежную сегментацию**: Комбинация энергии и ZCR для определения границ жестов
5. **Масштабируемость**: Модульная архитектура с легким добавлением новых шаблонов

Для полноценной реализации потребуется:
- Интеграция с библиотекой захвата аудио (PortAudio, RtAudio)
- Оптимизация БПФ (использование FFTW или аналогичной библиотеки)
- Обучение шаблонов (запись эталонных произношений букв)
- Настройка порогов и параметров под конкретное оборудование
