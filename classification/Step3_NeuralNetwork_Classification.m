%% ============================================================
% STEP 3
% КЛАССИФИКАЦИЯ ЧАСТИЧНЫХ РАЗРЯДОВ
%
% Метод:
%   Многослойная нейронная сеть (MLP)
%
% Классы:
%   Коронный
%   Поверхностный
%   Внутренний
%   Шум
%
% Включает:
%   1. Стратифицированное разделение 70/15/15
%   2. Нормализацию только по обучающей выборке
%   3. 5-кратную кросс-валидацию
%   4. Улучшенную нейронную сеть
%   5. Confusion Matrix
%   6. Accuracy
%   7. Precision
%   8. Recall
%   9. F1-score
%  10. ROC-кривые и AUC
%  11. Кривые обучения
%
% MATLAB R2025b
%% ============================================================

clear;
clc;
close all;

rng(42,"twister");

disp(' ');
disp('============================================================');
disp(' STEP 3: КЛАССИФИКАЦИЯ ЧАСТИЧНЫХ РАЗРЯДОВ');
disp('============================================================');

%% ============================================================
% 1. ЗАГРУЗКА ИСХОДНЫХ ДАННЫХ
%% ============================================================

load('PD_Dataset.mat');

% Проверка структуры
if ~exist('PD_Data','var')
    error('Переменная PD_Data не найдена в PD_Dataset.mat');
end

X = PD_Data.Features;
Labels = string(PD_Data.Labels(:));

% Convert dataset labels to Russian terminology
Labels(Labels == "Corona")  = "Коронный";
Labels(Labels == "Surface") = "Поверхностный";
Labels(Labels == "Internal") = "Внутренний";
Labels(Labels == "Noise")   = "Шум";

% Классы в фиксированном порядке
classNames = ["Коронный","Поверхностный","Внутренний","Шум"];

numClasses = numel(classNames);
numSamples = size(X,1);
numFeatures = size(X,2);

fprintf('\nКоличество образцов: %d\n',numSamples);
fprintf('Количество признаков: %d\n',numFeatures);
fprintf('Количество классов: %d\n',numClasses);

%% ============================================================
% 2. ПРОВЕРКА ДАННЫХ
%% ============================================================

if numFeatures ~= 3
    error('Ожидается 3 признака: амплитуда, фаза и ширина импульса.');
end

for c = 1:numClasses

    nClass = sum(Labels == classNames(c));

    fprintf('%-15s : %d образцов\n', ...
        classNames(c), nClass);

    if nClass == 0
        error('Класс "%s" отсутствует в наборе данных.', ...
            classNames(c));
    end

end

%% ============================================================
% 3. СТРАТИФИЦИРОВАННОЕ РАЗДЕЛЕНИЕ
%
% 70% - обучение
% 15% - валидация
% 15% - независимый тест
%% ============================================================

trainIdx = [];
valIdx   = [];
testIdx  = [];

for c = 1:numClasses

    idxClass = find(Labels == classNames(c));

    idxClass = idxClass(randperm(numel(idxClass)));

    n = numel(idxClass);

    nTrain = round(0.70*n);
    nVal   = round(0.15*n);

    trainIdx = [trainIdx; idxClass(1:nTrain)];

    valIdx = [valIdx; ...
        idxClass(nTrain+1:nTrain+nVal)];

    testIdx = [testIdx; ...
        idxClass(nTrain+nVal+1:end)];

end

% Перемешивание внутри каждой выборки
trainIdx = trainIdx(randperm(numel(trainIdx)));
valIdx   = valIdx(randperm(numel(valIdx)));
testIdx  = testIdx(randperm(numel(testIdx)));

XTrainRaw = X(trainIdx,:);
YTrain = categorical(Labels(trainIdx),classNames);

XValRaw = X(valIdx,:);
YVal = categorical(Labels(valIdx),classNames);

XTestRaw = X(testIdx,:);
YTest = categorical(Labels(testIdx),classNames);

fprintf('\n------------------------------------------------------------\n');
fprintf('Разделение данных:\n');
fprintf('Обучающая выборка     : %d (%.1f%%)\n', ...
    numel(trainIdx),100*numel(trainIdx)/numSamples);

fprintf('Валидационная выборка : %d (%.1f%%)\n', ...
    numel(valIdx),100*numel(valIdx)/numSamples);

fprintf('Тестовая выборка      : %d (%.1f%%)\n', ...
    numel(testIdx),100*numel(testIdx)/numSamples);

%% ============================================================
% 4. НОРМАЛИЗАЦИЯ
%
% ВАЖНО:
% Среднее и стандартное отклонение вычисляются ТОЛЬКО
% по обучающей выборке.
%% ============================================================

mu = mean(XTrainRaw,1);

sigma = std(XTrainRaw,0,1);

% Защита от деления на ноль
sigma(sigma == 0) = 1;

XTrain = (XTrainRaw - mu) ./ sigma;
XVal   = (XValRaw   - mu) ./ sigma;
XTest  = (XTestRaw  - mu) ./ sigma;

disp(' ');
disp('Нормализация выполнена только по обучающей выборке.');

%% ============================================================
% 5. 5-КРАТНАЯ КРОСС-ВАЛИДАЦИЯ
%
% Выполняется внутри обучающей выборки.
% Тестовая выборка здесь НЕ используется.
%% ============================================================

disp(' ');
disp('============================================================');
disp(' 5-КРАТНАЯ КРОСС-ВАЛИДАЦИЯ');
disp('============================================================');

K = 5;

cvAccuracy = zeros(K,1);

% Создание стратифицированных folds
foldID = zeros(numel(YTrain),1);

for c = 1:numClasses

    idxClass = find(YTrain == categorical(classNames(c),classNames));

    idxClass = idxClass(randperm(numel(idxClass)));

    for k = 1:numel(idxClass)

        foldID(idxClass(k)) = mod(k-1,K) + 1;

    end

end

for k = 1:K

    fprintf('\nКросс-валидация: Fold %d/%d\n',k,K);

    idxCVTrain = find(foldID ~= k);
    idxCVVal   = find(foldID == k);

    XCVTrain = XTrain(idxCVTrain,:);
    YCVTrain = YTrain(idxCVTrain);

    XCVVal = XTrain(idxCVVal,:);
    YCVVal = YTrain(idxCVVal);

    %% Архитектура сети

    layersCV = [

        featureInputLayer(numFeatures, ...
            Normalization="none", ...
            Name="Вход")

        fullyConnectedLayer(16, ...
            Name="Полносвязный_слой_1")

        reluLayer( ...
            Name="ReLU_1")

        dropoutLayer(0.10, ...
            Name="Dropout")

        fullyConnectedLayer(8, ...
            Name="Полносвязный_слой_2")

        reluLayer( ...
            Name="ReLU_2")

        fullyConnectedLayer(numClasses, ...
            Name="Выходной_слой")

        softmaxLayer( ...
            Name="Softmax")

    ];

    netCV = dlnetwork(layersCV);

    %% Параметры обучения

    miniBatch = 32;

    iterationsPerEpoch = ...
        max(1,floor(size(XCVTrain,1)/miniBatch));

    optionsCV = trainingOptions("adam", ...
        MaxEpochs=150, ...
        MiniBatchSize=miniBatch, ...
        InitialLearnRate=0.001, ...
        Shuffle="every-epoch", ...
        ValidationData={XCVVal,YCVVal}, ...
        ValidationFrequency=iterationsPerEpoch, ...
        ValidationPatience=15, ...
        OutputNetwork="best-validation", ...
        Metrics="accuracy", ...
        ExecutionEnvironment="cpu", ...
        Plots="none", ...
        Verbose=false);

    %% Обучение

    netCV = trainnet( ...
        XCVTrain, ...
        YCVTrain, ...
        netCV, ...
        "crossentropy", ...
        optionsCV);

    %% Проверка fold

    scoresCV = minibatchpredict( ...
        netCV,XCVVal, ...
        MiniBatchSize=miniBatch);

    YPredCV = scores2label( ...
        scoresCV,classNames);

    cvAccuracy(k) = mean(YPredCV == YCVVal);

    fprintf('Accuracy Fold %d = %.2f %%\n', ...
        k,100*cvAccuracy(k));

end

%% Итог кросс-валидации

cvMean = mean(cvAccuracy);
cvStd  = std(cvAccuracy);

fprintf('\n------------------------------------------------------------\n');
fprintf('Средняя точность 5-fold CV : %.2f %%\n',100*cvMean);
fprintf('Стандартное отклонение     : %.2f %%\n',100*cvStd);

%% ============================================================
% 6. ФИНАЛЬНАЯ НЕЙРОННАЯ СЕТЬ
%
% Обучение выполняется на обучающей выборке.
% Валидационная выборка используется для выбора
% лучшего состояния сети.
%% ============================================================

disp(' ');
disp('============================================================');
disp(' ФИНАЛЬНОЕ ОБУЧЕНИЕ НЕЙРОННОЙ СЕТИ');
disp('============================================================');

layers = [

    featureInputLayer(numFeatures, ...
        Normalization="none", ...
        Name="Входной_слой")

    fullyConnectedLayer(16, ...
        Name="Полносвязный_слой_1")

    reluLayer( ...
        Name="ReLU_1")

    dropoutLayer(0.10, ...
        Name="Dropout")

    fullyConnectedLayer(8, ...
        Name="Полносвязный_слой_2")

    reluLayer( ...
        Name="ReLU_2")

    fullyConnectedLayer(numClasses, ...
        Name="Выходной_слой")

    softmaxLayer( ...
        Name="Softmax")

];

net = dlnetwork(layers);

miniBatch = 32;

iterationsPerEpoch = ...
    max(1,floor(size(XTrain,1)/miniBatch));

options = trainingOptions("adam", ...
    MaxEpochs=200, ...
    MiniBatchSize=miniBatch, ...
    InitialLearnRate=0.001, ...
    Shuffle="every-epoch", ...
    ValidationData={XVal,YVal}, ...
    ValidationFrequency=iterationsPerEpoch, ...
    ValidationPatience=20, ...
    OutputNetwork="best-validation", ...
    Metrics="accuracy", ...
    ExecutionEnvironment="cpu", ...
    Plots="training-progress", ...
    Verbose=true);

%% Обучение

[net,info] = trainnet( ...
    XTrain, ...
    YTrain, ...
    net, ...
    "crossentropy", ...
    options);

disp(' ');
disp('Обучение завершено.');

%% ============================================================
% 7. ПРЕДСКАЗАНИЕ НА ТЕСТОВОЙ ВЫБОРКЕ
%% ============================================================

scoresTest = minibatchpredict( ...
    net,XTest, ...
    MiniBatchSize=miniBatch);

YPred = scores2label( ...
    scoresTest,classNames);

%% ============================================================
% 8. CONFUSION MATRIX
%% ============================================================

C = zeros(numClasses,numClasses);

for i = 1:numel(YTest)

    trueClass = find(classNames == string(YTest(i)));
    predClass = find(classNames == string(YPred(i)));

    C(trueClass,predClass) = ...
        C(trueClass,predClass) + 1;

end

%% ============================================================
% 9. ОСНОВНЫЕ МЕТРИКИ
%% ============================================================

accuracy = sum(diag(C)) / sum(C(:));

precision = zeros(numClasses,1);
recall    = zeros(numClasses,1);
f1score   = zeros(numClasses,1);

for c = 1:numClasses

    TP = C(c,c);

    FP = sum(C(:,c)) - TP;

    FN = sum(C(c,:)) - TP;

    if TP + FP > 0
        precision(c) = TP/(TP+FP);
    else
        precision(c) = 0;
    end

    if TP + FN > 0
        recall(c) = TP/(TP+FN);
    else
        recall(c) = 0;
    end

    if precision(c)+recall(c) > 0

        f1score(c) = ...
            2*precision(c)*recall(c)/ ...
            (precision(c)+recall(c));

    else
        f1score(c) = 0;

    end

end

macroPrecision = mean(precision);
macroRecall    = mean(recall);
macroF1        = mean(f1score);

%% ============================================================
% 10. ВЫВОД РЕЗУЛЬТАТОВ
%% ============================================================

disp(' ');
disp('============================================================');
disp(' РЕЗУЛЬТАТЫ НЕЗАВИСИМОГО ТЕСТИРОВАНИЯ');
disp('============================================================');

fprintf('Accuracy          : %.2f %%\n',100*accuracy);
fprintf('Macro Precision   : %.2f %%\n',100*macroPrecision);
fprintf('Macro Recall      : %.2f %%\n',100*macroRecall);
fprintf('Macro F1-score    : %.2f %%\n',100*macroF1);

disp(' ');
disp('Метрики по классам:');

for c = 1:numClasses

    fprintf('\n%s\n',classNames(c));
    fprintf('  Precision : %.2f %%\n',100*precision(c));
    fprintf('  Recall    : %.2f %%\n',100*recall(c));
    fprintf('  F1-score  : %.2f %%\n',100*f1score(c));

end

%% ============================================================
% 11. CONFUSION MATRIX — РУССКАЯ ВЕРСИЯ
%% ============================================================

figure('Color','w','Position',[150 150 800 650]);

imagesc(C);

colormap(parula);

colorbar;

axis square;

xticks(1:numClasses);
yticks(1:numClasses);

xticklabels(classNames);
yticklabels(classNames);

xlabel('Предсказанный класс');
ylabel('Истинный класс');

title('Матрица ошибок классификации');

for r = 1:numClasses
    for c = 1:numClasses

        text(c,r,num2str(C(r,c)), ...
            'HorizontalAlignment','center', ...
            'FontSize',12, ...
            'FontWeight','bold');

    end
end

saveas(gcf, ...
    'Рисунок_Шаг3_Матрица_ошибок.png');

%% ============================================================
% 12. ROC-КРИВЫЕ
%
% One-vs-Rest ROC
%% ============================================================

figure('Color','w','Position',[150 150 850 650]);

hold on;

aucValues = zeros(numClasses,1);

for c = 1:numClasses

    positive = double(YTest == ...
        categorical(classNames(c),classNames));

    score = scoresTest(:,c);

    [scoreSorted,order] = sort(score,'descend');

    positiveSorted = positive(order);

    TP = cumsum(positiveSorted);

    FP = cumsum(1-positiveSorted);

    totalPositive = sum(positive);

    totalNegative = numel(positive)-totalPositive;

    if totalPositive == 0 || totalNegative == 0
        continue;
    end

    TPR = TP/totalPositive;
    FPR = FP/totalNegative;

    % Добавление начальной точки
    FPR = [0;FPR];
    TPR = [0;TPR];

    % Удаление повторяющихся FPR
    [FPRunique,idxUnique] = unique(FPR);

    TPRunique = TPR(idxUnique);

    plot(FPRunique,TPRunique, ...
        'LineWidth',1.8);

    % AUC методом трапеций
    aucValues(c) = trapz(FPRunique,TPRunique);

end

% Диагональная линия случайного классификатора
plot([0 1],[0 1],'k--','LineWidth',1);

xlabel('False Positive Rate (FPR)');
ylabel('True Positive Rate (TPR)');

title('ROC-кривые многоклассовой классификации');

% ============================================================
% Легенда — исправленная версия
% ============================================================

legendLabels = cell(numClasses,1);

for c = 1:numClasses
    legendLabels{c} = sprintf('%s (AUC = %.3f)', ...
        char(classNames(c)),aucValues(c));
end

legend(legendLabels, ...
    'Location','southeast');

grid on;
box on;

xlim([0 1]);
ylim([0 1]);

saveas(gcf, ...
    'Рисунок_Шаг3_ROC_кривые.png');

%% ============================================================
% 13. КРИВЫЕ ОБУЧЕНИЯ (исправлено)
%% ============================================================
figure('Color','w','Position',[150 150 900 600]);
hold on;

trainHist = info.TrainingHistory;
plot(trainHist.Iteration, trainHist.Loss, 'LineWidth',1.5);

if ~isempty(info.ValidationHistory)
    valHist = info.ValidationHistory;
    plot(valHist.Iteration, valHist.Loss, 'LineWidth',1.5);
end

xlabel('Итерация');
ylabel('Функция потерь');
title('Кривые обучения нейронной сети');
legend({'Обучение','Валидация'}, 'Location','northeast');
grid on;
box on;
saveas(gcf, 'Рисунок_Шаг3_Кривые_обучения.png');
%% ============================================================
% 14. ТАБЛИЦА МЕТРИК
%% ============================================================

MetricTable = table( ...
    classNames(:), ...
    precision, ...
    recall, ...
    f1score, ...
    'VariableNames', ...
    {'Класс','Precision','Recall','F1_score'});

disp(' ');
disp('============================================================');
disp(' ТАБЛИЦА МЕТРИК');
disp('============================================================');

disp(MetricTable);

%% ============================================================
% 15. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
%% ============================================================

Results = struct();

Results.Network = net;

Results.ClassNames = classNames;

Results.ConfusionMatrix = C;

Results.Accuracy = accuracy;

Results.Precision = precision;

Results.Recall = recall;

Results.F1Score = f1score;

Results.MacroPrecision = macroPrecision;

Results.MacroRecall = macroRecall;

Results.MacroF1 = macroF1;

Results.CVAccuracy = cvAccuracy;

Results.CVMeanAccuracy = cvMean;

Results.CVStdAccuracy = cvStd;

Results.ROCAUC = aucValues;

Results.NormalizationMean = mu;

Results.NormalizationStd = sigma;

Results.TrainIndices = trainIdx;

Results.ValidationIndices = valIdx;

Results.TestIndices = testIdx;

save('PD_Final_Model.mat','Results');

%% ============================================================
% 16. ФИНАЛЬНЫЙ ОТЧЁТ
%% ============================================================

disp(' ');
disp('============================================================');
disp(' STEP 3 ЗАВЕРШЕН');
disp('============================================================');

fprintf('\n5-fold CV Accuracy : %.2f +/- %.2f %%\n', ...
    100*cvMean,100*cvStd);

fprintf('Test Accuracy      : %.2f %%\n', ...
    100*accuracy);

fprintf('Macro Precision    : %.2f %%\n', ...
    100*macroPrecision);

fprintf('Macro Recall       : %.2f %%\n', ...
    100*macroRecall);

fprintf('Macro F1-score     : %.2f %%\n', ...
    100*macroF1);

disp(' ');
disp('Сохранённые файлы:');

disp('PD_Final_Model.mat');
disp('Рисунок_Шаг3_Матрица_ошибок.png');
disp('Рисунок_Шаг3_ROC_кривые.png');
disp('Рисунок_Шаг3_Кривые_обучения.png');

disp('============================================================');