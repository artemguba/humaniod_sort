# G1 Inspire FTP: отдельная копия

Ветка `codex/g1-inspire-ftp`. Исходная ветка `main` не меняется.
Рабочий каталог сервера: `/mnt/data/home/guba_av/sotr_humanoid_ftp`.

Официальная модель:
[g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf](https://github.com/unitreerobotics/unitree_ros/blob/de7f712acbe0b9dde77ca4e1c35183396c2a9b82/robots/g1_description/g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf).
Ревизия `de7f712acbe0b9dde77ca4e1c35183396c2a9b82`.
Неизменённые URDF и лицензия включены в Git. Все 93 STL скачиваются
по этой же ревизии и проверяются по SHA-256 из `source_manifest.json`
(около 47 MB вместе с описанием).

## Создание на сервере

```bash
(
set -euo pipefail
ORIGINAL=/mnt/data/home/guba_av/sotr_humanoid
FTP=/mnt/data/home/guba_av/sotr_humanoid_ftp

mkdir -p "$FTP"
if [ ! -e "$FTP/repo" ]; then
    git clone --branch codex/g1-inspire-ftp --single-branch \
        https://github.com/artemguba/humaniod_sort.git "$FTP/repo"
else
    test "$(git -C "$FTP/repo" branch --show-current)" = codex/g1-inspire-ftp
    git -C "$FTP/repo" pull --ff-only
fi

"$ORIGINAL/envs/sotr_humanoid/bin/python" -B \
    "$FTP/repo/tools/create_ftp_copy.py" --source-root "$ORIGINAL" --root "$FTP"

SOTR_ROOT="$FTP" bash "$FTP/repo/sotr_g1_ftp/run.sh" --gui
)
```

Без окна: убрать `--gui`. По умолчанию используется физическая GPU 1;
для другой карты задать `SOTR_SIM_GPU=0`.
Повторный запуск использует готовый импорт; `--reimport` создаёт новый
каталог импорта. `--import-only` только собирает сцену.

Сцена и её зависимости копируются в `source_scene/`, без hardlink.
Импортированный робот хранится в `assets/unitree_g1_ftp/`.
Новая сцена — `scene_and_example_trajectory/scene.usda`: старый
`/World/Robot` полностью удаляется, вместо него добавляется FTP.
Положение таза и остальные объекты сцены сохраняются.
Общими через symlink остаются только `envs`, `models` и `unifolm-wla`.
Скрипты ничего туда не устанавливают; кэш, временные файлы и логи находятся
в новой копии. Это отдельная копия кода и сцены, с общими Python-окружениями.

## Что проверяет запуск

- Импорт через API Isaac Sim 6.0 `URDFImporter/URDFImporterConfig`.
- 97 URDF links, 53 подвижных сустава: 29 тела и 24 кистей.
  Из них 41 независимый и 12 зависимых.
- Фиксированный таз, положение суставов тела берётся из исходной сцены
  по совпадающим именам, кисти первоначально раскрыты.
- За восемь секунд кисти плавно сгибаются на 20% диапазона и раскрываются;
  запястья поворачиваются на ±0.04 rad. Ноги удерживаются.
- Координаты кистей и кончиков пальцев сравниваются с независимой FK из URDF,
  проверяются движение всех 12 приводов кистей, пределы суставов и дрейф таза.
- Сохраняются три набора из четырёх PNG: общий вид, голова, две кисти.

Шесть каналов WBT: `thumb_oc, thumb_lat, index, middle, ring, little`.
Для FTP это `thumb_2, thumb_1, index_1, middle_1, ring_1, little_1`.
Коэффициенты mimic берутся из URDF, включая цепь
`thumb_2 → thumb_3 ×0.8024 → thumb_4 ×0.9487`.
В этом адаптере mimic исполняется целевыми положениями всех 53 суставов;
mimic API импортёра удаляется, чтобы не было двух способов управления
зависимыми суставами. Это программная связь, без механического ограничения.

## Границы проверки

WLA не запускается. Прежние LoRA, экспертная траектория и калибровка камер
не применяются к FTP. Камеры в этом тесте синтетические и диагностические:
у этой URDF отсутствуют прежние `*_hand_camera_base_link`.
`left_base_link/right_base_link` — системы координат URDF кистей,
соответствие TCP обучающего датасета ещё не установлено.
Перевод команд пальцев через пределы суставов — приближение, не заводская
калибровка моторов. Наличие force-sensor links не создаёт тактильный датчик.

Использовать новый `sotr_g1_ftp/run.sh`. Старые команды запуска в остальных
разделах README относятся к исходному runtime и старому роботу.

Результаты: `logs/g1_ftp_*/report.json`, `trace.json`, `frames.json`, PNG.
Архив: `/home/guba_av/IsaacLab/Archive_from_PC/sotr_g1_ftp_result.zip`.
Ожидаемые маркеры: `FTP_SCENE_READY`, `FTP_PHYSICS_CHECK_PASS`,
`FTP_RESULT_ARCHIVE`. При ошибке отчёт и архив также сохраняются.

## Файлы интеграции

- `tools/create_ftp_copy.py`: копирует данные сцены и создаёт отдельный runtime.
- `fetch_assets.py`: скачивает и проверяет закреплённые STL.
- `model.py`: имена суставов, пределы, связи пальцев, FK.
- `scene.py`: заменяет робота и настраивает PhysX.
- `run_check.py`: импорт, физический тест, снимки, отчёт и архив.

Локальные тесты проверяют контракт URDF, связи пальцев, изоляцию копии и
замену USD слоёв. Настоящие импорт, RTX и PhysX проверяются на сервере.
