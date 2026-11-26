// Измеренные дважды буферизованные беллмановские прогоны на периодических декартовых сетках (порт scaling.py на C#).
//
// Копия для host-2 (Intel Core Ultra 9 275HX, 8 P-ядер + 16 E-ядер = 24 логических ядра; сетка воркеров 1..24).
// Протокол в остальном идентичен бенчмарку host-1.
//
// Запуск: `dotnet run -c Release -- <workers>`: один запуск измеряет ОДНО число воркеров (драйвер
// перебирает workers из 1, 2, 4, 8, 12, 16, 20, 24) и дописывает три строки (размерность 2, 3, 4) в
// scaling_csharp_h2.csv в папке sec3_4_scaling/results, которая находится подъёмом вверх от расположения
// бинарника. Перед новым прогоном удалите CSV. Равенство массивов между разными числами воркеров
// проверяет драйвер по столбцу контрольной суммы: последовательная сумма — детерминированная функция
// бит-в-бит совпадающего итогового массива.
//
// Бит-в-бит точность относительно портов на Python/Julia: начальное значение (double)i/n — IEEE-деление
// точных целых; в каждом узле best = old[i] + 0.01, затем минимум с соседями (shifted-1) и (shifted+1)
// + 0.01; циклический сдвиг delta*(1-grid), умноженный на stride. Контрольная сумма в CSV —
// последовательная сумма слева направо, поэтому её младшие биты могут отличаться от столбца Python
// (попарное суммирование) (а десятичные цифры median_seconds различаются из-за часов); инвариант —
// совпадение МАССИВОВ между повторениями, здесь оно проверяется с семантикой double.Equals.
using System.Diagnostics;
using System.Globalization;

class Program {
 const int Grid=24,Iterations=20,Reps=3;
 static readonly int[] Dims={2,3,4};
 static readonly int[] WorkerGrid={1,2,4,8,12,16,20,24};

 static void Sweep(double[] newv,double[] oldv,int grid,int stride,int lo,int hi) { // lo включительно, hi исключительно; 0-базовые
  for(int i0=lo;i0<hi;i0++){ // порядок узлов важен для бит-в-бит точности: сам узел, затем два соседа
   int coord=(i0/stride)%grid;
   double best=oldv[i0]+.01;
   int down=coord-1<0 ? (grid-1)*stride : -stride; // delta=-1 при завороте: delta*(1-grid)
   best=Math.Min(best,oldv[i0+down]+.01);
   int up=coord+1>=grid ? (1-grid)*stride : stride; // delta=+1 при завороте: delta*(1-grid)
   best=Math.Min(best,oldv[i0+up]+.01);
   newv[i0]=best;
  }
 }

 static (double seconds,double[] final) Benchmark(int dim,int workers) {
  int n=1; for(int d=0;d<dim;d++) n*=Grid; // Grid^dim, максимум 331776
  var old=new double[n];
  for(int i=0;i<n;i++) old[i]=(double)i/(double)n; // IEEE-деление точных целых
  var newv=new double[n];
  var chunks=new (int lo,int hi)[workers]; // те же границы кусков, что в ядре NumPy
  for(int i=0;i<workers;i++) chunks[i]=(n*i/workers,n*(i+1)/workers);
  var sw=Stopwatch.StartNew();
  for(int k=0;k<Iterations;k++){
   int stride=1; for(int d=0;d<k%dim;d++) stride*=Grid; // Grid^(k mod dim), целочисленная арифметика
   int st=stride;
   Parallel.For(0,chunks.Length,new ParallelOptions{MaxDegreeOfParallelism=workers},c=>{var(lo,hi)=chunks[c];Sweep(newv,old,Grid,st,lo,hi);});
   (old,newv)=(newv,old);
  }
  sw.Stop();
  return (sw.Elapsed.TotalSeconds,old);
 }

 static bool BitsSame(double[] a,double[] b){ // double.Equals: различает -0.0, согласован по NaN
  if(a.Length!=b.Length) return false;
  for(int i=0;i<a.Length;i++) if(!a[i].Equals(b[i])) return false;
  return true;
 }

 static double SeqSum(double[] v){ double s=0; for(int i=0;i<v.Length;i++) s+=v[i]; return s; } // последовательная сумма слева направо

 static string ResultsDir(){ // подъём вверх от расположения бинарника до папки sec3_4_scaling
  var dir=new DirectoryInfo(AppContext.BaseDirectory);
  for(int i=0;i<8 && dir!=null;i++,dir=dir.Parent) if(dir.Name=="sec3_4_scaling") return Path.Combine(dir.FullName,"results");
  return Path.GetFullPath(Path.Combine(AppContext.BaseDirectory,"..","..","..","..","results"));
 }

 static void Main(string[] args){
  CultureInfo.CurrentCulture=CultureInfo.InvariantCulture;
  int workers=args.Length>0?int.Parse(args[0],CultureInfo.InvariantCulture):1;
  if(Array.IndexOf(WorkerGrid,workers)<0) throw new Exception($"workers must be one of {string.Join(' ',WorkerGrid)}, got {workers}");
  string dest=ResultsDir(); Directory.CreateDirectory(dest); string csv=Path.Combine(dest,"scaling_csharp_h2.csv");
  bool needHeader=!File.Exists(csv)||new FileInfo(csv).Length==0;
  using(var w=File.AppendText(csv)){
   if(needHeader) w.WriteLine("dimension,nodes_per_axis,states,workers,median_seconds,checksum,two_array_bytes");
   foreach(int dim in Dims){
    var runs=new (double seconds,double[] final)[Reps];
    for(int r=0;r<Reps;r++) runs[r]=Benchmark(dim,workers);
    var times=new double[Reps]; for(int r=0;r<Reps;r++) times[r]=runs[r].seconds; Array.Sort(times); // медиана трёх повторений
    var baseline=runs[0].final;
    foreach(var run in runs) if(!BitsSame(run.final,baseline)) throw new Exception($"arrays of repetitions differ at dim={dim} workers={workers}");
    int states=1; for(int d=0;d<dim;d++) states*=Grid;
    var row=new object[]{dim,Grid,states,workers,times[1],SeqSum(baseline),16*states};
    w.WriteLine(string.Join(',',row)); Console.WriteLine(string.Join(',',row));
   }
  }
  Console.WriteLine(csv);
 }
}
