# humaniod_sort

Код проекта `sotr_humanoid`: Isaac Sim, G1 Inspire и UniFoLM-WLA.

Рабочий каталог сервера: `/mnt/data/home/guba_av/sotr_humanoid`.
GitHub хранит код. Окружения, веса, сцены, датасеты, видео и логи хранятся
на сервере и исключены через `.gitignore`.

## Текущее состояние

- Физический повтор `episode_0007` переносит деревянный брусок.
- Исходная WLA загружается без LoRA.
- Первая попытка WLA прервалась на 9,8 с из-за перекрытия левой камеры.
- Следующая проверка: камеры и системы координат кистей; без обучения.

Заводские привязки камер и точки захвата Unitree пока не подтверждены.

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
bash /mnt/data/home/guba_av/sotr_humanoid/sotr_wla_geometry_check/run.sh --gpu 1
```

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
