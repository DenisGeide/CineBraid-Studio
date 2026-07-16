# CineBraid Studio

**Локальный возобновляемый конвейер для создания музыкальных клипов с помощью нейросетей.**

CineBraid Studio принимает песню, название и творческое направление, анализирует музыку, готовит режиссёрскую концепцию и адаптивную раскадровку, создаёт изображения в Gemini, очищает их через ComfyUI, генерирует движение через Runway в Syntx.ai и собирает монтажный черновик с MP4, EDL и FCPXML для DaVinci Resolve.

Проект пока находится в стадии alpha и рассчитан прежде всего на Windows 11 с NVIDIA GPU. Автоматизация работает через браузерные интерфейсы сторонних сервисов, поэтому изменения их разметки, лимитов или правил могут потребовать обновления селекторов.

## Быстрый запуск

1. Установите [Python 3.11+](https://www.python.org/downloads/windows/), Chrome и Edge.
2. Установите и авторизуйте [Codex CLI](https://developers.openai.com/codex/cli).
3. Установите [ComfyUI Portable](https://github.com/comfy-org/ComfyUI) и [Impact Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack).
4. Положите совместимый SDXL inpainting checkpoint в `ComfyUI/models/checkpoints`.
5. Запустите:

```powershell
git clone https://github.com/DenisGeide/CineBraid-Studio.git
cd CineBraid-Studio
.\start_pipeline.bat
```

При первом запуске появятся локальные `pipeline_config.json` и `config.json`. Они не отправляются в Git. Полная настройка описана в [английской инструкции](docs/INSTALLATION.md).

## Что сохраняется

Все готовые материалы находятся в `projects/<project-id>/output/`: концепция и раскадровка, промпты, изображения до и после ComfyUI, видеошоты, музыка, итоговый MP4, EDL, FCPXML и JSON монтажной шкалы.

## Лицензия

Проект распространяется по [GNU AGPL-3.0](LICENSE). Им можно бесплатно пользоваться, его можно изменять и распространять. При распространении изменённой версии или предоставлении изменённой версии пользователям как сетевого сервиса необходимо предоставить соответствующий исходный код на тех же условиях.

Подробное английское описание находится в [README.md](README.md).
