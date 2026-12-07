# humaniod_sort

Код проекта `sotr_humanoid`: Isaac Sim, G1 Inspire и UniFoLM-WLA.

Рабочий каталог сервера: `/mnt/data/home/guba_av/sotr_humanoid`.
GitHub хранит код. Окружения, веса, сцены, датасеты, видео и логи хранятся
на сервере и исключены через `.gitignore`.

## Текущее состояние

- Физический повтор `episode_0007` переносит деревянный брусок.
- Исходная WLA загружается без LoRA.
- Первая попытка WLA прервалась на 9,8 с из-за перекрытия левой камеры.
- Диагностика 26.11.2026: все шесть движений X/Y/Z прошли, максимальная ошибка
  0,79 мм. Преобразование поз совпадает с кодом Unitree.
- Подтверждено перекрытие левой камеры геометрией робота. Старый вынос
  кистевых камер составлял 31,4/29,7 см.
- Компактное размещение камер около 8,4/11,1 см прошло проверку восьми поз;
  при запуске применяются сохранённые матрицы из отчёта.
- Штатные проверки Dex1 и WBT/Inspire завершились без LoRA. Проверка WBT
  охватила 60 с записи; это оценка предсказаний, а не физического захвата.
- Подготовлено сравнение WBT-сервера с оценщиком на одинаковых входах,
  затем одна физическая попытка после успешного сравнения.

Заводские привязки камер и точки захвата Unitree пока не подтверждены.

## Проверка на исходном примере Unitree

```bash
SOTR_ROOT=/mnt/data/home/guba_av/sotr_humanoid
git -C "$SOTR_ROOT/repo" pull --ff-only
env -u PYTHONPATH -u LD_LIBRARY_PATH \
  "$SOTR_ROOT/envs/unifolm_wla/bin/python" -u \
  "$SOTR_ROOT/repo/tools/unitree_reference.py" --root "$SOTR_ROOT" --gpu 0
```

Запускается неизменённый `eval_local_episode.py` Unitree из отдельной копии
зафиксированного коммита. Используются существующие базовые веса и официальный
`G1_Dex1_HangCup` (загрузка около 8,8 ГБ). Локальные серверы и адаптеры в
копию исходников не попадают. Пример не запускает Isaac Sim и не обучает модель:
он сравнивает предсказания с действиями записанного эпизода 0, максимум 900 кадров.
Ошибка на записи не измеряет успешность физического захвата в замкнутом контуре.

Перед загрузкой модели проверяются три камеры и соответствие нормализации
датасета базовым весам. Результат: графики абсолютных и относительных поз,
начальные изображения, лог и отчёт. Архив создаётся и при ошибке:
`/home/guba_av/IsaacLab/Archive_from_PC/sotr_wla_unitree_reference_result.zip`.

Источники: [штатная оценка Unitree](https://github.com/unitreerobotics/unifolm-wla/blob/main/docs/train_action_expert_en.md#evaluating-a-checkpoint),
[датасет HangCup](https://huggingface.co/datasets/unitreerobotics/G1_Dex1_HangCup).

### WBT с многопалыми кистями Inspire

```bash
SOTR_ROOT=/mnt/data/home/guba_av/sotr_humanoid
git -C "$SOTR_ROOT/repo" pull --ff-only
env -u PYTHONPATH -u LD_LIBRARY_PATH \
  "$SOTR_ROOT/envs/unifolm_wla/bin/python" -u \
  "$SOTR_ROOT/repo/tools/unitree_reference.py" \
  --root "$SOTR_ROOT" --gpu 0 --profile wbt-inspire
```

Используется официальный
[`G1_WBT_Inspire_Supermarket_Shelf_Organizing`](https://huggingface.co/datasets/unitreerobotics/G1_WBT_Inspire_Supermarket_Shelf_Organizing),
около 12,3 ГБ. Выбираются схема WBT и статистика `UnifoLM_WBT`; проверяется
наличие всех 12 каналов пальцев в состоянии и действиях. Эпизод 0 ограничен
1800 кадрами (60 с записи); модель не обучается, Isaac Sim не запускается.

Официальный оценщик выполняет загрузку модели и предсказания. Дополнительный
наблюдатель копирует результаты обратной нормализации после предсказания;
входы модели и вызов предсказания не изменяются. Кроме штатных графиков поз,
сохраняются график всех 12 каналов пальцев, ошибки по каналам и исходные массивы
предсказаний/эталона. Названия и порядок каналов берутся из метаданных датасета.
В штатных графиках поля `L_grip`/`R_grip` относятся к Dex1, а не к кистям Inspire.

Архив WBT: `/home/guba_av/IsaacLab/Archive_from_PC/sotr_wla_unitree_wbt_reference_result.zip`.

### Сравнение сервера и запуск физики

```bash
SOTR_ROOT=/mnt/data/home/guba_av/sotr_humanoid
git -C "$SOTR_ROOT/repo" pull --ff-only
"$SOTR_ROOT/envs/unifolm_wla/bin/python" "$SOTR_ROOT/repo/tools/deploy_server.py" --root "$SOTR_ROOT"
env -u PYTHONPATH -u LD_LIBRARY_PATH \
  "$SOTR_ROOT/envs/unifolm_wla/bin/python" -u "$SOTR_ROOT/repo/tools/wbt_parity.py" \
  --root "$SOTR_ROOT" --gpu 0 --samples 12 --with-physics --physics-duration 60
```

Тест использует уже скачанный WBT/Inspire. Проверяются одинаковые сырые RGB-кадры,
порядок камер, нормализованное состояние, маски и инструкция. До загрузки весов
входы должны совпасть. Затем один экземпляр модели выполняет штатный вызов и
вызов через реальный websocket/msgpack при одинаковом seed. Сравниваются все
54 нормализованные компоненты и декодированные позы, пальцы, ноги/талия и база.
Проверка отделяет обработку запросов от качества самой модели. Будущие команды
демонстрации во вход модели не передаются.

Функция `compare_inputs()` сохраняет список несовпадающих полей
(`different_fields`) и максимальную абсолютную разницу состояния
(`state_max_abs_error`). Подробности находятся в `comparison` файлов
`frame_<номер>_inputs.json` и в основном отчёте. NaN, бесконечности и несовпадающие
размеры состояния отклоняются; числовая ошибка при этом равна `null`.
Сравнение остаётся точным: величина ошибки не используется как допуск.

Исправлены отличия прежнего сервера: 320×448 заменено на штатные 336×448,
включена полная маска WBT (49 компонент), обработка изображений и нормализация
совпадают с оценщиком. Фильтрация исполнения при фиксированной базе остаётся
в контроллере симуляции, а не в маске выходного пространства модели.

`WBT_SERVER_PARITY_PASS` разрешает контрольный физический повтор и одну попытку
WLA с бруском на GPU 1. Веса остаются загружены на GPU 0 и повторно используются
проверенным сервером. При несовпадении физика не запускается. Прямой запуск
`sotr_wla_zero_shot/run.sh` тоже требует актуального успешного отчёта сравнения.
Проверенная ранее привязка камер применяется из сохранённого отчёта.

Единый архив сравнения и нового физического прогона:
`/home/guba_av/IsaacLab/Archive_from_PC/sotr_wla_wbt_parity_result.zip`.
Старый архив физики не включается, если новый прогон не создал свой архив.

## Подключение существующего сервера

Сервер уже должен содержать рабочие окружения, исходную сцену и данные
предыдущих экспериментов. Это перенос существующего проекта в Git,
а не установка Isaac Sim с нуля.

Первое подключение:

```bash
SOTR_ROOT=/mnt/data/home/guba_av/sotr_humanoid
git clone https://github.com/artemguba/humaniod_sort.git "$SOTR_ROOT/repo"
cd "$SOTR_ROOT/repo"
"$SOTR_ROOT/envs/unifolm_wla/bin/python" tools/deploy_server.py --root "$SOTR_ROOT"
```

Развёртывание копирует только исходники `sotr_wla_*` в уже используемые
каталоги сервера. Перед заменой изменённых файлов создаётся резервная копия
в `backups/code_deploy_<дата>/`. Данные и окружения не перемещаются.
Обновлять код нужно между запусками симуляции и серверов WLA.

Последующие обновления:

```bash
SOTR_ROOT=/mnt/data/home/guba_av/sotr_humanoid
git -C "$SOTR_ROOT/repo" pull --ff-only
"$SOTR_ROOT/envs/unifolm_wla/bin/python" \
  "$SOTR_ROOT/repo/tools/deploy_server.py" --root "$SOTR_ROOT"
```

После обновления команды запуска сохраняются:

```bash
bash /mnt/data/home/guba_av/sotr_humanoid/sotr_wla_geometry_check/run.sh \
  --gpu 1 --compare-compact \
  --run /mnt/data/home/guba_av/sotr_humanoid/logs/wla_zero_shot_wood_20261124_211047_134009
```

`COMPACT_CAMERA_CHECK_PASS` означает, что новое размещение прошло проверку
чёрных кадров на сохранённых позах. После этого разрешается новый запуск
исходной WLA. Эта проверка не подтверждает заводскую калибровку или успех
переноса. Сравнительные кадры и отчёт входят в обычный архив диагностики.

## Каталоги

- `sotr_wla_geometry_check`: проверка камер, кинематики и осей кистей.
- `sotr_wla_zero_shot`: исходная WLA без LoRA и контрольный повтор бруска.
- `sotr_wla_probe`, `sotr_wla_control`: первоначальное подключение к сцене.
- `sotr_wla_finetune`, `sotr_wla_recovery_v2`: предыдущие LoRA-эксперименты.
- `sotr_wla_diagnose`: контрольные повторы и диагностика.

## Работа с кодом

Редактировать файлы в Git-копии репозитория. Перед коммитом:

```bash
python tools/refresh_manifests.py
python tools/check_source.py --bash bash
git diff
git add <изменённые-файлы>
git commit -m "Описание изменения"
git push
```

Контрольные суммы исходников обновляются после изменения файлов. Хеши
исходных бинарных ассетов сохраняются: их наличие проверяется на сервере.
Для одинаковых хешей в Windows и Linux исходники используют LF.

Исходный UniFoLM-WLA устанавливается отдельно в `unifolm-wla/`:
https://github.com/unitreerobotics/unifolm-wla
