// Локальные подписи элементов Plotly, используемых на графиках Investor.
if (window.Plotly) {
  Plotly.register({
    moduleType: 'locale',
    name: 'ru',
    dictionary: {
      'Zoom': 'Выделить область', 'Pan': 'Переместить', 'Zoom in': 'Приблизить',
      'Zoom out': 'Отдалить', 'Autoscale': 'Подобрать масштаб', 'Reset axes': 'Сбросить масштаб',
      'Share chart...': 'Поделиться графиком', 'Produced with Plotly': 'Сделано в Plotly',
      'Toggle Spike Lines': 'Показать направляющие', 'Box Select': 'Выделить прямоугольником',
      'Lasso Select': 'Выделить произвольную область', 'Show closest data on hover': 'Ближайшее значение',
      'Compare data on hover': 'Сравнить значения', 'Download plot as a PNG': 'Скачать график в формате PNG',
      'Double-click to zoom back out': 'Дважды нажмите, чтобы вернуть масштаб',
      'Double-click on legend to isolate one trace': 'Дважды нажмите на название, чтобы оставить один ряд',
      'Taking snapshot - this may take a few seconds': 'Подготовка изображения…',
      'open': 'Открытие', 'high': 'Максимум', 'low': 'Минимум', 'close': 'Закрытие',
      'trace': 'ряд', 'Click to enter Colorscale title': 'Задать название шкалы'
    },
    format: {
      days: 'Воскресенье Понедельник Вторник Среда Четверг Пятница Суббота'.split(' '),
      shortDays: 'Вс Пн Вт Ср Чт Пт Сб'.split(' '),
      months: 'Январь Февраль Март Апрель Май Июнь Июль Август Сентябрь Октябрь Ноябрь Декабрь'.split(' '),
      shortMonths: 'янв фев мар апр май июн июл авг сен окт ноя дек'.split(' '),
      decimal: ',', thousands: ' ', grouping: [3], date: '%d.%m.%Y'
    }
  });
}
